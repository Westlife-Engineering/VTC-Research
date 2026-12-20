"""Verify full, unfiltered E002 run receipts before reading the target keys."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import re

from ivt.spec import RUNS, digest, put, read, sha, stable
from real_eval.scoring import load_run, resolve_runs
from real_eval.stimuli import Cohort, DESIGN, DESIGN_SHA, unique

from .host_records import HostRecord, freeze_request
from .panel import replay_plan
from .runner import reviewed_panel, SCHEMA, HOST_SHA, SELECTORS

BASE = RUNS / "E002/real-jobs"
IDENTITY = ("grid", "n", "k", "reference_n", "text_n", "position_hash", "selected", "selected_sha",
            "pre_position_hash", "input_hash", "visual_hash", "option_ids", "projection")
OUTPUT = ("first_hash", "option_logits", "first_id", "generated_ids", "raw_response")
METHOD = {"uniform": "uniform", "visionselector": "vs"}


def originals(listing):
    """Only the common 672 originals are compared. No controls or second projection enter effects."""
    found, receipts = {}, []
    cohort = Cohort()
    for job in resolve_runs([], [listing]):
        run = load_run(job, cohort, {"original", "control"})
        if run.summary["edge"] != 672 or run.summary["group"] != "original":
            continue
        for (qid, variant, _, arm, proj), answer in run.answers.items():
            assert variant == "original"
            if proj == "last" and (arm == "full" or arm.split("-")[0] in METHOD.values()):
                assert (qid, arm) not in found
                found[qid, arm] = answer
        receipts.append(run.receipt)
    return found, receipts


def compare_reference(qid, plan, answers, reference, ledger):
    if reference is None:
        return
    rows = [("full", "full")]
    rows.extend((f"{METHOD[x['selector']]}-{x['divisor']}", x["path_id"])
                for x in plan["starts"] if x["selector"] in METHOD)
    for arm, path in rows:
        x, y = reference[qid, arm], answers[path]
        if not all(x[k] == y[k] for k in IDENTITY):
            raise ValueError(f"E001 changed input or selected paths for {qid} {arm}")
        audit = ledger.setdefault(arm, Counter())
        audit.update(n=1)
        for field in OUTPUT:
            audit[field+"_changed"] += int(x[field] != y[field])


def checked_artifact(directory, relative, files):
    path = directory / relative
    assert path.is_relative_to(directory) and ".." not in path.parts and not path.is_symlink()
    assert [path.stat().st_size, sha(path)] == files[relative]
    return path


def verify_record(row, request, path, fingerprint, keep):
    assert HostRecord._capture(request, path, row).sha256 == fingerprint
    assert row["n"] == 576 and row["reference_n"] == 0 and row["projection"] == "last"
    assert row["selected"] == keep and row["k"] == (576 if keep is None else len(keep))
    assert row["length"] == row["text_n"] + row["k"]


def check_view(panel, item, reader, methods, threshold, band, truth, reference, ledger):
    name = item["view_id"]
    specs = item["artifacts"]
    assert len(specs) == len(panel.by_view[name]) + 1 == item["questions"] + 1
    packed = reader(specs[0])
    plan = packed["plan"]
    image = panel.images[name]
    assert plan["view_id"] == name and plan["mate_view_id"] == panel.mate(name)["view_id"]
    assert plan["pair"] == panel.pairs[name] and plan["image_sha256"] == image["rgb_sha256"]
    assert plan["cohort_sha256"] == panel.sha and tuple(plan["selectors"]) == methods
    assert plan["design_pair_count"] == panel.n
    assert all(sha(Path(__file__).with_name(k)) == fp for k, fp in plan["code_sha256"].items())
    paths = plan["unique"]
    assert len(paths) == item["paths"] and paths["full"] is None
    for key, keep in paths.items():
        if key != "full":
            assert key == "r-" + digest(keep) and keep == sorted(set(keep)) and 0 <= keep[0] <= keep[-1] < 576
    selection = packed["selection"]
    for start in plan["starts"]:
        method, d = start["selector"], start["divisor"]
        order = (selection["s0"]["order"][:576//d] if method=="s0"
                 else selection[f"{METHOD[method]}-{d}"]["selection_order"])
        assert sorted(order) == paths[start["path_id"]] and len(order) == 576//d
    counts = Counter()
    questions = []
    with panel.load(name) as rgb:
        for index, (stim, spec) in enumerate(zip(panel.by_view[name], specs[1:], strict=True)):
            actual = reader(spec)
            request = freeze_request(name, stim.question_id, rgb, stim.prompt)
            assert actual["plan_sha256"] == specs[0]["sha256"]
            assert actual["kind"] == stim.kind and actual["request"] == json.loads(stable(asdict(request)))
            answers, replays = actual["answers"], actual["replays"]
            assert paths.keys() == answers.keys() == actual["hashes"].keys()
            expected = replay_plan(plan, answers, stim.labels, threshold, band)
            assert expected == actual["replay"] and replays.keys() == set(expected["paths"])
            assert replays.keys() == actual["repeat_hash"].keys()
            online = {"full", *(x["path_id"] for x in plan["starts"])} if index == 0 else set()
            assert actual["uncached"] == {path: actual["hashes"][path] for path in online}
            counts.update(initial=len(answers), repeats=3*len(replays), uncached=len(online))
            for path, result in answers.items():
                verify_record(result, request, path, actual["hashes"][path], paths[path])
                assert result["nt"] <= stim.limit
                if path in replays:
                    assert len(replays[path]) == 3
                    for row, sig in zip(replays[path], actual["repeat_hash"][path], strict=True):
                        verify_record(row, request, path, sig, paths[path])
                        assert all(result[k] == row[k] for k in IDENTITY)
            compare_reference(stim.question_id, plan, answers, reference, ledger)
            gold = truth[stim.question_id]
            assert (gold["kind"], gold["view_id"], gold["prompt"]) == (stim.kind, name, stim.prompt)
            assert gold["answer"] in stim.labels
            questions.append(dict(question_id=stim.question_id, kind=stim.kind, labels=list(stim.labels),
                                  truth=gold["answer"], answers=answers, replays=replays))
    assert all(item[k] == counts[k] for k in ("initial", "repeats", "uncached"))
    return dict(plan=plan, questions=questions, category=image["category"],
                micro=panel.pairs[name]["visible_area_bin"] == "tiny")


def collect(jobs, panel, methods, threshold, band, cal_sha, final_sha, reference, ledger,
            evidence, expected_views):
    truth = unique(panel.rows("questions"), lambda q: q["question_id"])
    assert truth.keys() == panel.questions.keys()
    seen, lock, graph_lock = set(), None, None
    for job in jobs:
        assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}", job)
        directory = BASE / job
        req, ex = (read(directory / name) for name in ("request.json", "exit.json"))
        assert req["module"] == "diagnostics.runner" and req["experiment"] == "E002"
        assert req["run_id"] == ex["run_id"] == job and ex["rc"] == 0 and not ex["conflict"]
        files = ex["files"]
        for rel in ("request.json", "snapshot.json", "output/summary.json", "output/protocol.json"):
            checked_artifact(directory, rel, files)
        protocol = read(directory/"output/protocol.json")
        summary = read(directory/"output/summary.json")
        assert summary["protocol_sha256"] == files["output/protocol.json"][1]
        assert protocol["schema"] == SCHEMA and protocol["host_sha256"] == HOST_SHA
        graph = protocol.get("graph")
        if evidence and graph_lock != graph:
            raise ValueError("Readout implementation changed within the assessment")
        graph_lock = graph
        assert ("--verified-graph" in req["cmd"]) == bool(graph) == bool(summary.get("graph"))
        if graph:
            from . import accelerated
            assert graph == accelerated.proof(HOST_SHA, cal_sha)
            accelerated.verify(summary["graph"], summary["images"], ex["peak"])
        assert protocol["projection"] == "last" and tuple(protocol["selectors"]) == methods
        assert protocol["cohort_sha256"] == panel.sha and protocol["sealed"] == panel.sealed
        if panel.sealed:
            assert protocol["prelock_sha256"] == panel.lock["prelock_sha256"]
        assert protocol["calibration_sha256"] == cal_sha
        assert (protocol["threshold"], protocol["band"]) == (threshold, band)
        assert protocol["s0"] is None if not final_sha else protocol["s0"]["final_sha256"] == final_sha
        if lock is not None:
            assert lock == protocol["s0"]
        lock = protocol["s0"]
        names = panel.selected(protocol["scope"], protocol["index"], protocol["total"])
        assert names == protocol["names"] == [x["view_id"] for x in summary["images"]]
        assert not seen.intersection(names)
        seen.update(names)
        totals = Counter()
        def reader(spec):
            assert Path(spec["name"]).name == spec["name"] and spec["name"].endswith(".json.gz")
            name = "output/" + spec["name"]
            assert files[name] == [spec["bytes"], spec["sha256"]]
            path = checked_artifact(directory, name, files)
            with gzip.open(path, "rt") as stream:
                return json.load(stream)
        for info in summary["images"]:
            totals.update({k:info[k] for k in ("initial", "repeats", "uncached", "questions")})
            yield check_view(panel, info, reader, methods, threshold, band, truth, reference, ledger)
        evidence.append(dict(run_id=job, gpu=req["index"], device=req["device"], git=req["git"],
                             source=req["source"], images=len(names), counts=dict(totals), seconds=ex["seconds"],
                             peak=ex["peak"], protocol=summary["protocol_sha256"], s0=lock,
                             graph=graph, graph_counts=summary.get("graph"),
                             launcher_sha256=sha(directory/"exit.json"), summary=files["output/summary.json"][1]))
        print("accepted", job, len(names), len(seen), flush=True)
    if seen != set(expected_views):
        raise ValueError("missing or extra views for this frozen cohort")


def independent_pairs(rows, panel):
    """After verification, remove the whole design pair touching S0 checkpoint selection."""
    if panel.sealed or panel.sha != DESIGN_SHA:
        raise ValueError("This sensitivity is defined on the development design only")
    overlap = set(panel.lock["overlap_groups"]["design_s0"])
    if not overlap or {row["group_id"] for row in panel.images.values()
                       if row["overlaps_s0_design"]} != overlap:
        raise ValueError("S0 intersection does not match the original design receipt")
    omitted = {panel.pairs[name]["pair_id"] for name, row in panel.images.items()
               if row["group_id"] in overlap}
    skipped = Counter()
    for row in rows:
        pair = row["plan"]["pair_id"]
        if pair in omitted:
            skipped[pair] += 1
        else:
            yield row
    if skipped != Counter({pair:2 for pair in omitted}):
        raise ValueError("Incomplete verification of the excluded S0 design pair")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--e001-runs", type=Path)
    p.add_argument("--panel", type=Path, default=DESIGN)
    p.add_argument("--panel-sha256", default=DESIGN_SHA)
    p.add_argument("--calibration-sha256", required=True)
    p.add_argument("--final-sha256")
    p.add_argument("--prelock-sha256")
    p.add_argument("--scope", choices=("quick", "all"), required=True)
    p.add_argument("--selectors", choices=SELECTORS, nargs="+", default=list(SELECTORS))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--analysis", choices=("effects", "matchcheck", "power", "disjoint"), default="effects")
    args = p.parse_args()
    methods = tuple(args.selectors)
    assert __debug__ and ("s0" in methods) == bool(args.final_sha256)
    if args.analysis == "power" and (args.panel_sha256 != DESIGN_SHA or
                                    args.panel.resolve() != DESIGN.resolve() or args.prelock_sha256):
        p.error("power requires the original development cohort")
    jobs = [s.strip() for s in args.runs.read_text().splitlines() if s.strip()]
    assert jobs and len(jobs) == len(set(jobs))
    panel, threshold, band = reviewed_panel(args.panel, args.panel_sha256, methods, args.final_sha256,
                                           args.calibration_sha256, args.prelock_sha256)
    assert (args.e001_runs is None) == panel.sealed
    if args.analysis == "disjoint" and (panel.sealed or args.scope != "all" or "s0" not in methods):
        p.error("disjoint requires complete S0 development receipts")
    ref, original_runs = originals(args.e001_runs) if not panel.sealed else (None, [])
    names = panel.selected(args.scope, 0, 1)
    evidence, ledger = [], {}
    output = args.output
    assert not output.exists()
    rows = collect(jobs, panel, methods, threshold, band, args.calibration_sha256, args.final_sha256, ref,
                   ledger, evidence, names)
    if args.verify_only:
        assert sum(1 for _ in rows) == len(names)
        output.mkdir(parents=True)
        summary = None
    else:
        if args.analysis == "matchcheck":
            from .matchcheck import analyze
        elif args.analysis == "power":
            from .power import analyze
        else:
            from .effects import analyze
        if args.analysis == "disjoint":
            rows = independent_pairs(rows, panel)
        analyze(rows, threshold, band, output)
        summary = sha(output/"summary.json")
    put(output/"evidence.json", dict(scope=args.scope, cohort=panel.sha, images=len(names), jobs=evidence,
        calibration=args.calibration_sha256, selectors=methods, e001=original_runs, comparisons=ledger,
        analysis="verification" if args.verify_only else args.analysis,
        effects=summary if args.analysis == "effects" else None, summary_sha256=summary,
        wrapper=sha(Path(__file__)), runs_sha256=sha(args.runs)))
    print("evidence", sha(output/"evidence.json"), ledger, flush=True)


if __name__ == "__main__":
    main()
