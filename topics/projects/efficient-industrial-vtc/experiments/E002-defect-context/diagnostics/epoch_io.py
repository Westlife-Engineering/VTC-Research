"""CPU verification of E002 checkpoint-probe launcher, inputs and original outputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path

import torch

from ivt.model import tensor_hash
from ivt.spec import ROOT as WORKTREE, digest, read, sha
from s0.records import is_digest

from . import accelerated, epoch_probe as probe, receipts, residual_summary
from .editplan import DIVISORS, GRID
from .host_records import freeze_request
from .panel import replay_flags
from .residual import require


N = GRID.n
PATHS = {probe.arm_id(arm): arm for arm in probe.ARMS}
CORE = ("E002-defect-context/diagnostics/epoch_probe.py", "E002-defect-context/diagnostics/epoch_io.py",
        "E002-defect-context/diagnostics/residual.py", "E001-lightweight-routing/real_eval/job.py",
        "E001-lightweight-routing/real_eval/quality.py", "E001-lightweight-routing/real_eval/scoring.py",
        "E001-lightweight-routing/real_eval/stimuli.py", "E001-lightweight-routing/ivt/model.py",
        "E003-real-iad-scorer/valgate.py", "E003-real-iad-scorer/s0/fit4096.py",
        "E003-real-iad-scorer/s0/head.py", "E003-real-iad-scorer/s0/e001.py")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def selector_records(rows):
    require(rows.keys() == {probe.head_id(*key) for key in probe.CHECKPOINTS},
            "Frozen head roster differs from selection receipt")
    select = {probe.FULL: None}
    traces = {}
    for head, epoch in probe.CHECKPOINTS:
        trace = rows[probe.head_id(head, epoch)]
        scores, order = trace["logits"], trace["order"]
        require(len(scores) == N and all(map(finite, scores))
                and order == sorted(range(N), key=lambda i: (-scores[i], i))
                and trace["keep"].keys() == {str(d) for d in DIVISORS},
                f"Invalid stable merger-grid ranking for {head}/{epoch}")
        keeps = {}
        for divisor in DIVISORS:
            keep = trace["keep"][str(divisor)]
            require(keep == sorted(order[:N // divisor]),
                    f"Raster keep differs from the retained ranking prefix for {head}/{epoch}/{divisor}")
            select[head, epoch, divisor] = keep
            keeps[divisor] = keep
        traces[head, epoch] = dict(order=order, logits=scores, keep=keeps)
    return select, traces


def input_identity(row, visual_hash, selections):
    require(is_digest(visual_hash), "Missing full merger feature fingerprint")
    input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
    positions = torch.tensor(row["positions"], dtype=torch.long)
    require(input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.shape[1] > N
            and positions.shape == (3, 1, input_ids.shape[1])
            and input_ids.tolist() == row["input_ids"] and positions.tolist() == row["positions"]
            and bool((input_ids >= 0).all()) and bool((positions >= 0).all()),
            "Invalid frozen host input IDs or M-RoPE positions")
    query = torch.nonzero(input_ids[0] == probe.IMAGE_TOKEN).flatten()
    require(query.numel() == N and bool((query.diff() == 1).all()),
            "Expected the original complete raster-ordered visual prefix")
    start, end = int(query[0]), int(query[-1]) + 1
    common = dict(grid=[[1, 48, 48]], n=N, reference_n=0, text_n=input_ids.shape[1] - N,
                  projection="last", visual_hash=visual_hash, input_hash=tensor_hash(input_ids),
                  pre_position_hash=tensor_hash(positions))
    identities = {}
    for key, keep in selections.items():
        if keep is None:
            k, pos_hash, keep_hash = N, common["pre_position_hash"], None
        else:
            rows = torch.tensor(keep, dtype=torch.long)
            selected_positions = torch.cat((positions[:, :, :start],
                                            positions.index_select(2, query.index_select(0, rows)),
                                            positions[:, :, end:]), dim=2)
            k, pos_hash, keep_hash = len(keep), tensor_hash(selected_positions), tensor_hash(rows)
        identities[probe.arm_id(key)] = dict(common, k=k, length=common["text_n"] + k,
                                             selected=keep, position_hash=pos_hash, selected_sha=keep_hash)
    return identities


def check_result(result, request, path, signature, expected, stim):
    receipts.verify_record(result, request, path, signature, expected["selected"])
    require(all(result[key] == value for key, value in expected.items()),
            f"Actual B1 input or original visual positions changed for {request.question_id}/{path}")
    ids, options, logits = (result[key] for key in ("generated_ids", "option_ids", "option_logits"))
    require(0 < len(ids) == result["nt"] <= stim.limit and result["first_id"] == ids[0]
            and isinstance(result["raw_response"], str) and is_digest(result["first_hash"])
            and all(type(i) is int and i >= 0 for i in ids + options)
            and len(set(options)) == len(logits) == len(options) == len(stim.labels)
            and all(map(finite, logits)), "Invalid original token, option or first-logit evidence")
    eos = ids[-1] in probe.EOS
    require(result["stop"] == ("eos" if eos else "limit")
            and not probe.EOS.intersection(ids[:-1]) and (eos or len(ids) == stim.limit),
            "Generated length or stop does not match the frozen B1 decode policy")
    if stim.kind == "binary":
        require(options == [9454, 2753]
                and all(finite(result[key]) for key in ("s", "yes", "no"))
                and result["s"] == result["yes"] - result["no"], "Invalid fixed Yes/No score")


def check_question(row, panel, name, rgb, stim, identities, threshold, band, fresh):
    request = freeze_request(name, stim.question_id, rgb, stim.prompt)
    require(row["request"] == (asdict(request) | {"source_hw": list(request.source_hw)})
            and row["kind"] == stim.kind, "Question changed its frozen image or original prompt")
    answers, replays = row["answers"], row["replays"]
    require(answers.keys() == row["hashes"].keys() == PATHS.keys(), "Missing or unexpected original generation")
    for path, answer in answers.items():
        check_result(answer, request, path, row["hashes"][path], identities[path], stim)
        require(answer["option_ids"] == answers["full"]["option_ids"], "Question option IDs changed between arms")
    flags = replay_flags(list(answers.values()), stim.labels, threshold, band)
    expected = set(PATHS) if flags else set()
    require(flags == row["replay_flags"] and replays.keys() == row["repeat_hashes"].keys() == expected,
            "Replay trigger or all-arm replay roster changed")
    for path, runs in replays.items():
        hashes = row["repeat_hashes"][path]
        require(len(runs) == len(hashes) == probe.REPEATS, "Incomplete original-prompt replay set")
        for result, signature in zip(runs, hashes, strict=True):
            check_result(result, request, path, signature, identities[path], stim)
            require(result["option_ids"] == answers[path]["option_ids"], "Option IDs changed during replay")
    require(row["uncached"] == (row["hashes"] if fresh else {}),
            "Fresh eager verification is missing or differs from the production host result")
    return (request.question_id, {PATHS[path]: answers[path] for path in PATHS},
            {PATHS[path]: replays[path] for path in PATHS if path in replays})


def check_view(item, packed, panel, threshold, band):
    name = item["view_id"]
    require(packed["view_id"] == name, "Readout belongs to another design view")
    keeps, traces = selector_records(packed["selectors"])
    stimuli, raw = panel.by_view[name], packed["questions"]
    require(len(stimuli) == item["questions"] == len(raw), "View changed its frozen question count")
    questions, counts = [], Counter(initial=0, repeats=0, uncached=0)
    with panel.load(name) as rgb:
        for i, (stim, row) in enumerate(zip(stimuli, raw, strict=True)):
            expected = input_identity(row, packed["visual_hash"], keeps)
            q = check_question(row, panel, name, rgb, stim, expected, threshold, band, i == 0 and name in panel.quick)
            questions.append(q)
            counts.update(initial=len(q[1]), repeats=probe.REPEATS * len(q[2]), uncached=len(row["uncached"]))
    require(all(item[key] == count for key, count in counts.items()), "View generation counts changed")
    return questions, traces


def verified_job(ref, panel, roster, threshold, band, records, graph):
    # The tag is fixed by the command's pair range and validated together with all launcher artifacts.
    require(probe.JOB_ID.fullmatch(ref[0]), "Invalid gpu41 job ID")
    tag = read(probe.JOBS / ref[0] / "request.json")["tag"]
    directory, status, request, actual, evidence, artifact = residual_summary.launcher(
        probe.JOBS, ref, probe.EXPERIMENT, probe.MODULE, tag)
    first, last = actual["pairs"]
    names = probe.span(panel, roster, first, last)
    args = probe.run_args(first, last)
    require(tag == probe.tag(first, last) and request["cmd"][-len(args):] == args,
            "Launcher command does not bind the design pair interval")
    require(actual == probe.protocol(panel, names, threshold, band, first, last, records, graph),
            "Checkpoint, host, design, calibration or reading protocol differs")
    snapshot = read(artifact("snapshot.json"))
    workspace = Path(__file__).resolve().parents[2]
    for relative in CORE:
        path = workspace / relative
        key = str(path.relative_to(WORKTREE))
        require(snapshot.get(key) == sha(path) == sha(directory / "source" / key),
                f"Source snapshot changed for {relative}")
    for filename in ("pip.freeze", "s2prune.diff", "assets.json"):
        require(snapshot.get(filename) == sha(probe.RUNS / "provenance" / filename),
                f"Frozen launcher provenance changed for {filename}")
    summary_path = artifact("output/summary.json")
    summary = read(summary_path)
    images = summary["images"]
    require(summary["schema"] == probe.SCHEMA and summary["protocol_sha256"] == evidence["protocol_sha256"]
            and [item["view_id"] for item in images] == names, "Incomplete or mismatched endpoint receipt")
    require(0 < summary["peak_allocated"] <= summary["peak_reserved"], "Invalid job memory accounting")
    accelerated.verify(summary["graph"], images, max(status["peak"], summary["peak_reserved"]))
    results, traces = {}, {}
    counts = Counter()
    for i, item in enumerate(images):
        name = item["view_id"]
        require(item == read(artifact(f"output/view-{i:03d}.json")), "View endpoint receipt changed")
        spec = item["artifact"]
        require(spec["name"] == digest(name)[:32] + "-epoch.json.gz", "Wrong raw evidence path for view")
        packed = residual_summary._read_packed(spec, artifact)
        results[name], traces[name] = check_view(item, packed, panel, threshold, band)
        counts.update({key: item[key] for key in ("initial", "repeats", "uncached", "questions")})
    return results, traces, evidence | {"pairs": [first, last], "counts": dict(counts),
                                        "summary_sha256": sha(summary_path), "graph_counts": summary["graph"]}


def load_jobs(jobs):
    require(__debug__, "Receipt verification requires Python assertions")
    panel, names, threshold, band, _, graph, records, _ = probe.checked_inputs()
    views, selections, accepted = {}, {}, []
    for ref in jobs:
        rows, traces, receipt = verified_job(ref, panel, names, threshold, band, records, graph)
        require(views.keys().isdisjoint(rows), "Overlapping completed pair ranges")
        views.update(rows)
        selections.update(traces)
        accepted.append(receipt)
    require(views.keys() == set(names), "Missing design views; complete disjoint pair coverage is required")
    protocol = probe.protocol(panel, names, threshold, band, 0, probe.PAIR_COUNT, records, graph)
    evidence = dict(protocol=protocol, protocol_sha256=digest(protocol), selections=selections,
                    checkpoints=records, jobs=sorted(accepted, key=lambda row: row["pairs"]),
                    threshold=threshold, band=band)
    return [(name, views[name]) for name in names], evidence
