"""B1 Real-IAD intervention panels on the frozen E001 host. No online timing claims."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import os
from pathlib import Path
import time

import torch

from ivt.route import Arm, Selector
from ivt.spec import RUNS, digest, put, sha, stable
from real_eval.quality import generate
from real_eval.scoring import read_calibration
from real_eval.stimuli import Cohort, DESIGN, DESIGN_SHA
from s0.capture import TRAIN_GRID
from s0.e001 import host_components
from s0.fit4096 import load_evaluation_head
from s0.head import budget_count, rank_rows, select_rows
from s0.records import code_fingerprint, read_json

from .editplan import build, DIVISORS, GRID, SELECTORS
from .host_records import freeze_request, HostRecord, prepare_query
from .operators import host_keep
from .panel import Panel, replay_plan

SCHEMA = "real-iad-e002-interventions-v1"
S0 = RUNS / "E003/real-s0"
CALIBRATION = RUNS / "E002/calibration.json"
SOURCE = "833a3919af09c9520874fe009f281663c161796f2f99fbd449ce10d739134057"
TRAIN = "9b829839c23853274bd40e915165f88df091b66970bd39a887f59bba62261785"
DESIGN_FEATURES = "adae936f051dccd2e3580519571e797b4860df244c3108829e1a815d4d5e9ef8"
HOST_SHA = "efb8160a5a8f4d3973d95e8664c75e38405967f8fa9968aabb8550c0b638da09"
S0_SHA = "9c15e406952c1deeaeac524b35feb89317be589aea943d56b33fce38d6dd5c44"


def pointwise(final_sha, host_sha, device):
    """Accept only a completed common stopping decision and its cumulative winner."""
    formal = S0 / "formal"
    last = read_json(formal / "final.json", final_sha)
    end = last["epoch"]
    assert end >= 20 and end % 10 == 0 and not last["extend"] and last["next_epoch"] is None
    assert last["source_sha256"] == code_fingerprint() == S0_SHA and host_sha == HOST_SHA
    if last.get("schema") == "real-iad-s0-validation-v2":
        import valgate
        winner = last["heads"]["pointwise"]["validation_best"]
        head = valgate.restore(formal, last, "pointwise", device)
        _, run, _ = valgate.selected(winner, "pointwise")
        assert run["train"]["sha256"] == TRAIN and run["design"]["sha256"] == DESIGN_FEATURES
        for split in ("train", "design"):
            assert run[split]["host_sha256"] == host_sha and run[split]["source_sha256"] == SOURCE
        return head, dict(head="pointwise", final_sha256=final_sha, end=end, epoch=winner["epoch"],
                          model_sha256=winner["model_sha256"], summary_sha256=winner["summary_sha256"],
                          choice="validation_best", loss=winner["loss"], replay=last["replay"])
    assert read_json(formal / f"decision-{end:03d}.json", final_sha) == last
    assert last["relative_threshold"] == .005 and set(last["heads"]) == {"pointwise", "local", "global"}
    for kind, entry in last["heads"].items():
        root = formal / f"epoch-{end:03d}" / kind
        assert root == Path(entry["directory"]) and not entry["trigger"]
        summary = read_json(root / "summary.json", entry["summary_sha256"])
        run = read_json(root / "run.json", entry["run_sha256"])
        assert summary["run_sha256"] == entry["run_sha256"] and summary["outcome"] == "passed"
        assert run["head"] == kind and run["code_sha256"] == S0_SHA
        assert summary["last"] == end and run["schedule_sha256"] == last["schedule_sha256"]
        assert run["train"]["sha256"] == TRAIN and run["design"]["sha256"] == DESIGN_FEATURES
    entry = last["heads"]["pointwise"]
    root = Path(entry["directory"])
    summary = read_json(root / "summary.json", entry["summary_sha256"])
    if end == 20:
        choice = "best"
        winner = next(r for r in summary["epochs"] if r["epoch"] == summary["best"])
    else:
        choice, winner = "extended_best", summary["extended_best"]
    model_sha = winner["model"]["sha256"]
    head = load_evaluation_head(root, entry["summary_sha256"], model_sha, kind="pointwise",
                                choice=choice, source_sha256=SOURCE, host_sha256=host_sha,
                                device=device)
    head.requires_grad_(False).eval()
    return head, dict(head="pointwise", final_sha256=final_sha, end=end, epoch=winner["epoch"],
                      model_sha256=model_sha, summary_sha256=entry["summary_sha256"], choice=choice)


def select(p, router, head, methods):
    assert p.shape == (24, 24) and p.query.shape == (576, 3584) and p.ref_n == 0
    selections, trace = {}, {}
    for method in methods:
        if method == "s0":
            scores = head(p.query, TRAIN_GRID)
            order = rank_rows(scores)
            trace[method] = dict(order=order.tolist(), logits=scores.tolist())
        for divisor in DIVISORS:
            k = budget_count(576, divisor)
            if method == "s0":
                keep = select_rows(order, k)
            else:
                arm = Arm("vs" if method == "visionselector" else "uniform", divisor)
                keep, detail = router.pick(arm, p, trace=True)
                trace[arm.name] = detail
            assert keep.shape == (k,)
            selections[method, divisor] = tuple(keep.tolist())
    return selections, trace


def bound_answer(host, p, stim, keep, request, path, replay_engine=None):
    result = (generate(host, p, stim, keep, "last") if replay_engine is None
              else replay_engine.generate(p, stim, keep))
    record = HostRecord._capture(request, path, result)
    assert result["selected"] == (keep.tolist() if keep is not None else None)
    return result, record.sha256


def write_gzip(folder, name, value):
    path = folder / (name + ".json.gz")
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=2) as stream:
        stream.write(stable(value) + "\n")
    return dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size)


def reviewed_panel(root, expected, methods, final_sha, calibration_sha, prelock_sha=None):
    if expected != DESIGN_SHA:
        # Full controls and edits must share the same complete prelock verification.
        from .controls import review_inputs
        if not prelock_sha:
            raise ValueError("A review run requires its independently registered prelock")
        panel, spec, threshold, band = review_inputs(root, expected, prelock_sha, calibration_sha)
        if tuple(spec["selectors"]) != methods:
            raise ValueError("Frozen selector roster changed")
        training = spec["artifacts"]["training"]["sha256"] if "s0" in methods else None
        if final_sha != training:
            raise ValueError("Frozen S0 endpoint changed")
        return panel, threshold, band
    assert root.resolve() == DESIGN.resolve() and prelock_sha is None
    panel = Panel(root, expected)
    assert not panel.sealed
    assert sha(CALIBRATION) == calibration_sha
    threshold, band = read_calibration(CALIBRATION, Cohort())
    return panel, threshold, band


@torch.inference_mode()
def execute_image(host, router, head, panel, name, methods, threshold, band, folder, replay_engine=None):
    rgb = panel.load(name)
    artifacts, started = [], time.monotonic()
    question_count = calls = repeated = online = 0
    prefix = digest(name)[:32]
    for j, stim in enumerate(panel.by_view[name]):
        request = freeze_request(name, stim.question_id, rgb, stim.prompt)
        prepared = prepare_query(host, request, rgb, stim.prompt)
        p = prepared.prompt
        assert prepared.grid == GRID and request.image_id == name
        selected, evidence = select(p, router, head, methods)
        if j == 0:
            starts, selectors = selected, evidence
            plan = build(panel.root, panel.images[name], panel.mate(name),
                         p.query.float().cpu().numpy(), starts,
                         review_sha=panel.sha if panel.sealed else None)
            assert tuple(plan["selectors"]) == methods
            artifacts.append(write_gzip(folder, prefix+"-plan", dict(plan=plan, selection=selectors)))
            print("manifest", prefix, len(plan["unique"]), "paths", len(plan["trace"]),
                  "tests", artifacts[0]["sha256"], flush=True)
        else:
            assert selected == starts and selectors == evidence
        indices = {path: host_keep(p, GRID, tuple(rows) if rows is not None else tuple(range(GRID.n)))
                   for path, rows in plan["unique"].items()}
        answers, checks = {}, {}
        for path, keep in indices.items():
            answers[path], checks[path] = bound_answer(host, p, stim, keep, request, path, replay_engine)
        calls += len(answers)
        assert {r["visual_hash"] for r in answers.values()} == {answers["full"]["visual_hash"]}
        if j == 0:
            visual = answers["full"]["visual_hash"]
        assert answers["full"]["visual_hash"] == visual
        replay = replay_plan(plan, answers, stim.labels, threshold, band)
        replays, repeat_hash = {}, {}
        for path in replay["paths"]:
            rows = [bound_answer(host, p, stim, indices[path], request, path, replay_engine) for _ in range(3)]
            replays[path] = [r for r, _ in rows]
            repeat_hash[path] = [sig for _, sig in rows]
            repeated += len(rows)
        # Compare an uncached B1 path to every selector and Full on one prompt per view.
        uncached = {}
        if j == 0:
            paths = ["full", *(row["path_id"] for row in plan["starts"])]
            for path in dict.fromkeys(paths):
                fresh = prepare_query(host, request, rgb, stim.prompt).prompt
                assert select(fresh, router, head, methods) == (starts, selectors)
                row, sig = bound_answer(host, fresh, stim, indices[path], request, path)
                assert sig == checks[path] and row == answers[path]
                uncached[path] = sig
                online += 1
                del fresh
        artifacts.append(write_gzip(folder, prefix+"-"+stim.kind,
            dict(request=asdict(request), kind=stim.kind, answers=answers, hashes=checks,
                 plan_sha256=artifacts[0]["sha256"], replay=replay, replays=replays,
                 repeat_hash=repeat_hash, uncached=uncached)))
        question_count += 1
        print("question", prefix, stim.kind, len(answers), len(replays), round(time.monotonic()-started,2),
              flush=True)
    rgb.close()
    return dict(view_id=name, questions=question_count, paths=len(plan["unique"]), artifacts=artifacts,
                initial=calls, repeats=repeated, uncached=online, seconds=time.monotonic()-started)


def run(args, folder):
    methods = tuple(args.selectors)
    assert methods and tuple(k for k in SELECTORS if k in methods) == methods
    assert ("s0" in methods) == bool(args.final_sha256)
    panel, threshold, band = reviewed_panel(args.panel, args.panel_sha256, methods, args.final_sha256,
                                           args.calibration_sha256, args.prelock_sha256)
    names = panel.selected(args.scope, args.index, args.total)
    Host, host_sha = host_components()
    assert host_sha == HOST_SHA
    replay_engine = graph = None
    if args.verified_graph:
        from . import accelerated
        graph = accelerated.proof(host_sha, args.calibration_sha256)
    host = Host()
    router = Selector({"uniform", "vs"} if "visionselector" in methods else {"uniform"}, host.device)
    head, record = pointwise(args.final_sha256, host_sha, host.device) if "s0" in methods else (None, None)
    protocol = dict(schema=SCHEMA, host_sha256=host_sha, cohort_sha256=panel.sha, scope=args.scope,
                    sealed=panel.sealed, index=args.index, total=args.total, names=names, selectors=methods,
                    threshold=threshold, band=band, calibration_sha256=args.calibration_sha256,
                    projection="last", s0=record, prelock_sha256=args.prelock_sha256)
    if graph:
        protocol["graph"] = graph
        replay_engine = accelerated.CheckedReplay(host)
    put(folder / "protocol.json", protocol)
    results = []
    for n, name in enumerate(names):
        item = execute_image(host, router, head, panel, name, methods, threshold, band, folder, replay_engine)
        results.append(item)
        put(folder / f"view-{n:03d}.json", item)
        print("view", n+1, len(names), item["initial"], item["repeats"], round(item["seconds"],2), flush=True)
    stats = replay_engine.stats() if replay_engine else None
    if replay_engine:
        accelerated.verify(stats, results, torch.cuda.max_memory_reserved())
    put(folder / "summary.json", dict(protocol_sha256=sha(folder/"protocol.json"), images=results, graph=stats,
                    peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, default=DESIGN)
    p.add_argument("--panel-sha256", default=DESIGN_SHA)
    p.add_argument("--calibration-sha256", required=True)
    p.add_argument("--final-sha256")
    p.add_argument("--prelock-sha256")
    p.add_argument("--verified-graph", action="store_true")
    p.add_argument("--scope", choices=("quick", "rest", "all"), required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--total", type=int, default=1)
    p.add_argument("--selectors", choices=SELECTORS, nargs="+", default=list(SELECTORS))
    run(p.parse_args(), Path(os.environ["REAL_OUTPUT"]))


if __name__ == "__main__":
    main()
