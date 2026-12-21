"""Verify the full design, identify additional cross-head flips, then release aggregate D effects."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from ivt.spec import ROOT, RUNS, digest, put, read, sha
from real_eval.stimuli import unique
from diagnostics import (accelerated, effects, effects_reads, effects_stats, epoch_io, epoch_probe,
                         receipts, residual, residual_design as rd, residual_replay as replay,
                         residual_summary as pilot, runner)
from diagnostics.panel import replay_flags
from diagnostics.residual import require
import residual_effects as stats

HERE = Path(__file__).resolve().parent
POINT = "df7d9e8a1ce24468c065b589f84678330da5dd603514a785821a7e921b6cc2ee"
EPOCH = "5c0bf1409b8aacd269a4fc5e6ea5afdb57f3955dd857029ac848d9254d8b0df2"
PILOTS = {
    "local": ("20261221T105319Z-gpu41-af50e1fd69d44ed0ba01b740e31a7edb",
              "2a34166a08755cb4d385de89fb1fbf0ddf750e0187dfedd407ed70d8bbab5ac2"),
    "global": ("20261221T110330Z-gpu41-6fba13e1f233498c8a194a1438b388f9",
               "fc23e6b4f157079f5507bef1dcbf50b61cc891cd9d27d6f97b4bdd0300527064"),
}


def parse_runs(listing, expected):
    require(sha(listing) == expected, "New residual job list")
    jobs = {}
    for line in listing.read_text().splitlines():
        kind, number, job, pin = line.split()
        key = kind, int(number)
        require(residual.JOB_ID.fullmatch(job) and key not in jobs, "Duplicate part or invalid run ID")
        jobs[key] = (job, pin)
    require(set(jobs) == {(k, i) for k in residual.HEADS for i in range(rd.TOTAL)}
            and len({ref[0] for ref in jobs.values()}) == len(jobs), "Incomplete head coverage or duplicate run")
    return jobs


def closed_part(batch, kind, index, ref):
    """Bind to the actual planned roster and weights, then defer decoding to one view at a time."""
    panel, _, tau, band = batch
    directory, status, request, actual, evidence, artifact = pilot.launcher(
        residual.JOBS, ref, residual.EXPERIMENT, rd.MODULE, rd.tag(kind, index))
    args = rd.command(kind, index)
    require(request["cmd"][-len(args):] == args and actual == rd.protocol(*batch, kind, index),
            "Wrong head, checkpoint, launcher command, subset or graph")
    snapshot = read(artifact("snapshot.json"))
    for rel in (*epoch_io.CORE, "E002-defect-context/diagnostics/residual_design.py"):
        file = HERE.parent/rel
        key = str(file.relative_to(ROOT))
        require(snapshot.get(key) == sha(file) == sha(directory/"source"/key), "Run implementation differs")
    for name in ("pip.freeze", "s2prune.diff", "assets.json"):
        require(snapshot.get(name) == sha(RUNS/"provenance"/name), "Changed launcher provenance")
    summary_path = artifact("output/summary.json")
    summary = read(summary_path)
    images = summary["images"]
    require(summary["schema"] == rd.SCHEMA and summary["protocol_sha256"] == evidence["protocol_sha256"]
            and [item["view_id"] for item in images] == actual["names"]
            and 0 < summary["peak_allocated"] <= summary["peak_reserved"], "Incomplete supplementary run")
    accelerated.verify(summary["graph"], images, max(status["peak"], summary["peak_reserved"]))
    truth = unique(panel.rows("questions"), lambda r: r["question_id"])
    require(truth.keys() == panel.questions.keys(), "Inconsistent design questions")

    def reader(spec):
        packed = pilot._read_packed(spec, artifact)
        if "selection" in packed:
            trace = packed["selection"]["s0"]
            values = trace["logits"]
            require(len(values) == 576 and all(map(effects_reads.finite, values))
                    and trace["order"] == sorted(range(576), key=lambda i: (-values[i], i)),
                    "Residual scores and selected rows disagree")
        return packed

    def decode(item):
        return receipts.check_view(panel, item, reader, residual.SLOT, tau, band, truth, None, {})

    loaders = {}
    for i, item in enumerate(images):
        require(item == read(artifact(f"output/view-{i:03d}.json")), "View receipt changed")
        loaders[item["view_id"]] = lambda item=item: decode(item)
    counts = {k: sum(item[k] for item in images) for k in ("initial", "repeats", "uncached", "questions")}
    return loaders, dict(evidence, head=kind, index=index, views=len(images), counts=counts,
                         summary_sha256=sha(summary_path), gpu=request["index"])


def residual_views(batch, kind, jobs):
    panel, names, tau, band = batch
    quick = panel.selected("quick", 0, 1)
    checkpoint = residual.checkpoint(*residual.terminal(), kind)
    graph = accelerated.proof(runner.HOST_SHA, residual.CAL_SHA)
    views, first = pilot.load_residual(PILOTS[kind], panel, quick, tau, band, checkpoint, graph)
    loaders = {r["plan"]["view_id"]: (lambda r=r: r) for r in views}
    records = []
    for index in range(rd.TOTAL):
        block, evidence = closed_part(batch, kind, index, jobs[kind, index])
        require(not loaders.keys() & block.keys(), "Duplicate physical view within one head")
        loaders.update(block)
        records.append(evidence)
    require(loaders.keys() == set(names), "Residual roster incomplete")
    return loaders, dict(pilot=first, rest=records, checkpoint=checkpoint)


def load_epoch():
    path = HERE/"results/epoch-all/evidence.json"
    require(sha(path) == EPOCH, "Original twelve-checkpoint evidence changed")
    proof = read(path)
    views, details = epoch_io.load_jobs([(r["job"], r["exit_sha256"]) for r in proof["jobs"]])
    require(details["jobs"] == proof["jobs"] and details["checkpoints"] == proof["checkpoints"]
            and details["protocol_sha256"] == proof["protocol_sha256"], "Checkpoint controls differ")
    answers = {(name, q): (a, r) for name, questions in views for q, a, r in questions}
    require(len(answers) == 566, "Missing original design controls")
    return answers


def pointwise(batch, subset=None):
    panel, names, tau, band = batch
    path = HERE/"results/receipts/design/evidence.json"
    require(sha(path) == POINT, "Pointwise receipts changed")
    source = read(path)
    entries = source["jobs"] if subset is None else [source["jobs"][i] for i in subset]
    expected = names if subset is None else [n for j in entries for n in read(
        receipts.BASE/j["run_id"]/"output/protocol.json")["names"]]
    evidence = []
    yield from receipts.collect([r["run_id"] for r in entries], panel, runner.SELECTORS, tau, band,
                                residual.CAL_SHA, residual.FINAL_SHA, None, {}, evidence, expected)
    require(evidence == entries, "Pointwise jobs differ from the main D study")

def bind_paths(qid, paths, answers, threshold, band, counts, needed):
    """Compare the same D role across heads, without using the gold answer."""
    results = [q["answers"][p] for p, q in zip(paths, answers, strict=True)]
    counts["role_groups"] += 1
    labels = tuple(answers[0]["labels"])
    require(all(q["question_id"] == qid and tuple(q["labels"]) == labels for q in answers),
            "Misaligned cross-head question")
    if not replay_flags(results, labels, threshold, band):
        return
    counts["triggered_groups"] += 1
    for path, q, result in zip(paths, answers, results, strict=True):
        counts["triggered_slots"] += 1
        if path in q["replays"]:
            copies = q["replays"][path]
            require(len(copies) == 3 and all(r == result for r in copies), "Unstable within-head replay")
            counts["replayed_slots"] += 1
        else:
            counts["additional_slots"] += 1
            key = (qid, path)
            keep = result["selected"]
            require(path == "r-" + digest(keep), "Wrong D replay path")
            spec = dict(question_id=qid, path=path, keep=keep, expected_sha256=digest(result))
            require(needed.setdefault(key, spec) == spec, "Inconsistent replay target")


def identical(questions, counts):
    """A question and raster ID determine one host input even across roles or operators."""
    by_path = {}
    for q in questions:
        for path, result in q["answers"].items():
            if path in by_path:
                require(by_path[path] == result, "Same question and raster path changed raw output")
                counts["same_input_checks"] += 1
                counts["same_full_checks"] += int(path == "full")
            else:
                by_path[path] = result


def check_cross(items, controls, tau, band, counts, needed):
    heads = [items[h] for h in stats.HEADS]
    starts, _, traces = zip(*(pilot._shape(r) for r in heads), strict=True)
    name = heads[0]["plan"]["view_id"]
    require(all(item["plan"]["view_id"] == name for item in heads), "Mismatched residual view")
    for questions in zip(*(r["questions"] for r in heads), strict=True):
        qid = questions[0]["question_id"]
        require(all(q["question_id"] == qid for q in questions), "Question mismatch")
        identical(questions, counts)
        original, repeated = controls[name, qid]
        for q, start, head in zip(questions, starts, stats.HEADS, strict=True):
            paths = {"full": epoch_probe.FULL, **{p: (head, 4, d) for d, p in start.items()}}
            require(len(paths) == 3 and all(q["answers"][p] == original[a] for p, a in paths.items()),
                    "Original Full or head inputs/outputs differ from checkpoint study")
            counts["original_checks"] += 3
        for d in pilot.DIVISORS:
            arms = [(head, 4, d) for head in stats.HEADS]
            if replay_flags([original[a] for a in arms], tuple(questions[0]["labels"]), tau, band):
                counts["original_triples_triggered"] += 1
                require(all(a in repeated and repeated[a] == [original[a]]*3 for a in arms),
                        "Incomplete cross-head replays for the original short sets")
        if questions[0]["kind"] not in stats.KINDS[heads[0]["plan"]["case"]["visibility"]]:
            continue
        for d in pilot.DIVISORS:
            for op in effects.DEFECT:
                by_head = [t[d, op] for t in traces]
                if any(row["reason"] is not None for rows in by_head for row in rows):
                    continue
                for triple in zip(*by_head, strict=True):
                    require(len({row["seed"] for row in triple}) == 1, "Misaligned D edit seeds")
                    for arm in ("target", "ordinary"):
                        paths = [effects._arms(row)[arm] for row in triple]
                        bind_paths(qid, paths, questions, tau, band, counts, needed)


def join(batch, source, loaders, controls, counts, needed):
    seen = set()
    for main in source:
        view = main["plan"]["view_id"]
        require(view not in seen, "Repeated anchor")
        seen.add(view)
        items = {"pointwise": main, **{k: load[view]() for k, load in loaders.items()}}
        check_cross(items, controls, *batch[2:], counts, needed)
        yield items


def audit(batch, jobs, listing_sha):
    panel, names, tau, band = batch
    controls = load_epoch()
    loaders, heads = {}, {}
    for h in residual.HEADS:
        loaders[h], heads[h] = residual_views(batch, h, jobs)
    source = dict(epoch=EPOCH, pointwise=POINT, listing_sha256=listing_sha,
                  design_sha256=panel.sha, heads=heads)
    counts, needed = Counter(), {}
    items = join(batch, pointwise(batch), loaders, controls, counts, needed)
    return source, items, counts, needed


def execute(listing, pin, output, extra):
    require(__debug__ and not output.exists() and not output.is_symlink(), "Use a new output and enable assertions")
    jobs = parse_runs(listing, pin)
    batch = epoch_probe.design()
    source, triples, counts, needed = audit(batch, jobs, pin)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)/"release"
        dest.mkdir()
        if extra:
            summary = stats.export(triples, *batch[2:], dest)
            require(summary["views"] == 192 and summary["categories"] == 24
                    and set(summary["views_by_visibility"].values()) == {96}, "Incorrect design coverage")
        else:
            require(sum(1 for _ in triples) == 192, "Incomplete D replay audit")
        require(counts["original_checks"] == 566*9 and counts["same_full_checks"] == 2*566
                and counts["triggered_slots"] ==
                counts["additional_slots"] + counts["replayed_slots"] == 3*counts["triggered_groups"],
                "Incomplete replay coverage")
        queue = dict(schema=replay.REQUEST_SCHEMA, design_sha256=runner.DESIGN_SHA,
                     source_sha256=digest(source), rows=[needed[k] for k in sorted(needed)])
        if not extra:
            put(dest/"requests.json", queue)
            put(dest/"source.json", source)
            put(dest/"audit.json", dict(counts=counts, requests=len(needed), sha256=sha(dest/"requests.json")))
            print(read(dest/"audit.json"))
        else:
            requests, manifest_sha, job, exit_sha = extra
            replay_proof = replay.verify(job, exit_sha, Path(requests), manifest_sha)
            require(read(Path(requests)) == queue and replay_proof["requests"] == len(needed)
                    and replay_proof["repeats"] == 3*len(needed) and replay_proof["mismatches"] == 0,
                    "Cross-head replays do not match the exact missing paths")
            files = {}
            for file in sorted(dest.glob("*.csv")):
                with file.open(newline="", encoding="utf-8") as f:
                    rows = sum(1 for _ in csv.reader(f))-1
                files[file.name] = dict(sha256=sha(file), bytes=file.stat().st_size, rows=rows)
            codes = [receipts, rd, residual, pilot, epoch_io, epoch_probe, effects, effects_reads,
                     effects_stats, stats, replay]
            scripts = [Path(m.__file__) for m in codes] + [Path(__file__)]
            put(dest/"evidence.json", dict(summary, sources=source, source_sha256=digest(source),
                cross_head=dict(counts=counts, evidence=replay_proof), files=files,
                implementation={p.name: sha(p) for p in scripts}))
            print(counts, sha(dest/"evidence.json"))
        dest.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--release-after-replay", nargs=4, metavar=("REQUESTS", "SHA256", "RUN", "EXIT_SHA256"))
    a = p.parse_args()
    execute(a.runs, a.sha256, a.output, a.release_after_replay)
