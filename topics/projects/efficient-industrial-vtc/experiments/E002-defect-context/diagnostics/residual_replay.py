"""Replay the missing cross-head E002 comparisons on the frozen design prompts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import re

import torch

from ivt.model import tensor_hash
from ivt.spec import E1, ROOT, RUNS, digest, put, read, sha
from s0.e001 import host_components
from s0.manifest import is_digest
from s0.records import _pairs, read_locked

from . import accelerated, epoch_io, epoch_probe, residual, residual_design, residual_summary, runner
from .editplan import DIVISORS, GRID
from .host_records import freeze_request, prepare_query
from .operators import host_keep
from .residual import require


MODULE = "diagnostics.residual_replay"
EXPERIMENT = residual.EXPERIMENT
TAG = "cross-replay"
REQUEST_SCHEMA = "e002-residual-cross-requests-v1"
SCHEMA = "e002-residual-cross-replay-v1"
REPEATS = 3
EDGE = 672
RAW_STEM = "replays"
RAW_NAME = RAW_STEM + ".json.gz"
REQUEST_NAME = "requests.json"
BUDGETS = {GRID.n // divisor for divisor in DIVISORS}
CORE = (
    Path(__file__),
    Path(epoch_probe.__file__),
    Path(epoch_io.__file__),
    Path(residual.__file__),
    Path(residual_design.__file__),
    Path(residual_summary.__file__),
    *(E1 / name for name in ("real_eval/job.py", "real_eval/quality.py", "real_eval/scoring.py",
                             "real_eval/stimuli.py", "ivt/model.py")),
    *(E1.parent / "E003-real-iad-scorer/s0" / name for name in ("e001.py", "records.py")),
)


def load_requests(path: Path, manifest_sha: str) -> tuple[dict, bytes]:
    data = read_locked(path, manifest_sha)
    manifest = json.loads(data, object_pairs_hook=_pairs)
    require(isinstance(manifest, dict)
            and manifest.keys() == {"schema", "design_sha256", "source_sha256", "rows"}
            and manifest["schema"] == REQUEST_SCHEMA and manifest["design_sha256"] == runner.DESIGN_SHA
            and is_digest(manifest["source_sha256"])
            and isinstance(manifest["rows"], list) and manifest["rows"], "Invalid blind design manifest")
    seen = set()
    for row in manifest["rows"]:
        require(isinstance(row, dict) and row.keys() == {"question_id", "path", "keep", "expected_sha256"},
                "Invalid blind replay request fields")
        question, path_id, keep, expected = (row[k] for k in ("question_id", "path", "keep", "expected_sha256"))
        require(isinstance(question, str) and question.strip() == question and bool(question)
                and isinstance(keep, list) and len(keep) in BUDGETS
                and all(type(i) is int and 0 <= i < GRID.n for i in keep) and keep == sorted(set(keep))
                and path_id == "r-" + digest(keep) and is_digest(expected), "Invalid original retained path")
        key = question, path_id
        require(key not in seen, "Duplicate question and retained path")
        seen.add(key)
    return manifest, data


def group_requests(panel, manifest):
    require(not panel.sealed and panel.sha == manifest["design_sha256"], "Expected the frozen unsealed design")
    grouped = {}
    for row in manifest["rows"]:
        question = row["question_id"]
        stim = panel.questions.get(question)
        require(stim is not None and stim.variant == "original" and stim.repeat == 0,
                f"Question {question!r} is outside the original design roster")
        grouped.setdefault(question, []).append(row)
    return grouped


def checked_design(manifest):
    panel, names, _, _ = epoch_probe.design()
    residual_design.groups(panel, names)
    return panel, group_requests(panel, manifest)


def protocol(manifest, manifest_sha, graph):
    return dict(schema=SCHEMA, role="design", scope=TAG, sealed=False, cohort_sha256=runner.DESIGN_SHA,
                host_sha256=runner.HOST_SHA, calibration_sha256=residual.CAL_SHA, projection="last",
                edge=EDGE, grid=list(GRID.shape), requests_sha256=manifest_sha,
                source_sha256=manifest["source_sha256"], repeats=REPEATS, graph=graph)


def command(requests, manifest_sha):
    return ["-m", MODULE, "run", "--requests", str(requests), "--sha256", manifest_sha]


def check_launcher(request, job, requests, manifest_sha):
    index, device, cmd = (request[k] for k in ("index", "device", "cmd"))
    require((request["run_id"], request["experiment"], request["module"], request["tag"], request["cwd"])
            == (job, EXPERIMENT, MODULE, TAG, str(E1))
            and type(index) is int and index in range(8)
            and isinstance(device, str) and re.fullmatch(r"GPU-[0-9a-f-]+", device)
            and isinstance(cmd, list) and len(cmd) == 13 and all(isinstance(part, str) for part in cmd)
            and cmd[:3] == ["taskset", "-c", f"{index * 16}-{index * 16 + 7}"]
            and Path(cmd[3]).is_absolute() and cmd[4:6] == ["-B", "-u"]
            and cmd[6:] == command(requests, manifest_sha), "Launcher command or device differs")


def output_folder(requests, manifest_sha):
    folder = Path(os.environ["REAL_OUTPUT"]).resolve(strict=True)
    job = folder.parent.name
    require(__debug__ and folder.name == "output" and folder.parent.parent == residual.JOBS.resolve()
            and residual.JOB_ID.fullmatch(job) and not any(folder.iterdir()), "Expected a new launcher output")
    request = read(folder.parent / "request.json")
    check_launcher(request, job, requests, manifest_sha)
    require(request["device"] == os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["IVT_GPU"]
            and torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expected one isolated launcher GPU")
    return folder


@torch.inference_mode()
def execute_question(host, engine, panel, question_id, rows):
    stim = panel.questions[question_id]
    view = panel.by_name[stim.native_image]["view_id"]
    with panel.load(view) as rgb:
        request = freeze_request(view, question_id, rgb, stim.prompt)
        prepared = prepare_query(host, request, rgb, stim.prompt, edge=EDGE)
    require(prepared.grid == GRID, "Host changed the frozen 672px query grid")
    paths, mismatches = [], 0
    for row in rows:
        path = row["path"]
        keep = host_keep(prepared.prompt, GRID, tuple(row["keep"]))
        repeats = []
        for _ in range(REPEATS):
            result, signature = runner.bound_answer(host, prepared.prompt, stim, keep, request, path, engine)
            repeats.append(dict(result=result, sha256=signature))
            mismatches += digest(result) != row["expected_sha256"]
        paths.append(dict(path=path, repeats=repeats))
    return dict(request=asdict(request), paths=paths), mismatches


def check_stats(stats, repeats, peak):
    routes = stats["routes"]
    require(isinstance(routes, dict) and routes
            and routes.keys() <= {"graph", "unsupported", "priming", "headroom", "long"}
            and all(type(n) is int and n > 0 for n in routes.values()) and sum(routes.values()) == repeats
            and type(stats["peak_device_bytes"]) is int
            and 0 < stats["peak_device_bytes"] < accelerated.g.MAX_DEVICE_BYTES
            and 0 < peak < accelerated.g.MAX_DEVICE_BYTES,
            "Incomplete or over-budget replay routes")
    if routes.get("graph"):
        accelerated.verify(stats, [{"initial": 0, "repeats": repeats}], peak)
    else:
        require(stats["eager_layouts"] == [], "Unexpected graph comparison in an eager-only run")


def run(requests, manifest_sha):
    requests = requests.resolve(strict=True)
    folder = output_folder(requests, manifest_sha)
    manifest, data = load_requests(requests, manifest_sha)
    panel, grouped = checked_design(manifest)
    Host, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Frozen B1 host changed")
    graph = accelerated.proof(host_sha, residual.CAL_SHA)
    with (folder / REQUEST_NAME).open("xb") as stream:
        stream.write(data)
    put(folder / "protocol.json", protocol(manifest, manifest_sha, graph))
    host = Host()
    engine = accelerated.CheckedReplay(host)
    questions, mismatches = [], 0
    for qid, rows in grouped.items():
        item, changed = execute_question(host, engine, panel, qid, rows)
        questions.append(item)
        mismatches += changed
        print("question", len(questions), len(grouped), len(rows), changed, flush=True)
    raw = runner.write_gzip(folder, RAW_STEM,
                           dict(schema=SCHEMA, questions=questions))
    repeats = len(manifest["rows"]) * REPEATS
    stats = engine.stats()
    peak = torch.cuda.max_memory_reserved()
    check_stats(stats, repeats, peak)
    put(folder / "summary.json",
        dict(schema=SCHEMA, protocol_sha256=sha(folder / "protocol.json"), requests=len(manifest["rows"]),
             questions=len(grouped), repeats=repeats, mismatches=mismatches, artifact=raw, graph=stats,
             peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=peak))


def launch(gpu, requests, manifest_sha):
    from real_eval.job import launch as launch_single

    requests = requests.resolve(strict=True)
    manifest, _ = load_requests(requests, manifest_sha)
    checked_design(manifest)
    with (RUNS / f"gpu-{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return launch_single(gpu, EXPERIMENT, TAG, MODULE, command(requests, manifest_sha)[2:])


def check_results(raw, panel, grouped):
    require(raw.keys() == {"schema", "questions"} and raw["schema"] == SCHEMA
            and isinstance(raw["questions"], list) and len(raw["questions"]) == len(grouped),
            "Incomplete replay question roster")
    completed = mismatches = 0
    for (qid, expected_rows), item in zip(grouped.items(), raw["questions"], strict=True):
        stim = panel.questions[qid]
        view = panel.by_name[stim.native_image]["view_id"]
        with panel.load(view) as rgb:
            request = freeze_request(view, qid, rgb, stim.prompt)
        require(item.keys() == {"request", "paths"}
                and item["request"] == (asdict(request) | {"source_hw": list(request.source_hw)})
                and isinstance(item["paths"], list) and len(item["paths"]) == len(expected_rows),
                "Replay differs from the frozen question or path roster")
        for row, actual in zip(expected_rows, item["paths"], strict=True):
            path, keep = row["path"], row["keep"]
            require(actual.keys() == {"path", "repeats"} and actual["path"] == path
                    and isinstance(actual["repeats"], list) and len(actual["repeats"]) == REPEATS,
                    f"Incomplete replay of {qid}/{path}")
            identity = dict(grid=[[1, 48, 48]], selected=keep,
                            selected_sha=tensor_hash(torch.tensor(keep, dtype=torch.long)))
            for repeat in actual["repeats"]:
                require(repeat.keys() == {"result", "sha256"}, "Missing raw host result or signature")
                result = repeat["result"]
                epoch_io.check_result(result, request, path, repeat["sha256"], identity, stim)
                mismatches += digest(result) != row["expected_sha256"]
                completed += 1
    return completed, mismatches


def check_snapshot(directory, snapshot):
    for path in CORE:
        path = path.resolve(strict=True)
        relative = str(path.relative_to(ROOT))
        require(snapshot.get(relative) == sha(path) == sha(directory / "source" / relative),
                f"Launcher source differs for {relative}")
    for name in ("pip.freeze", "s2prune.diff", "assets.json"):
        require(snapshot.get(name) == sha(RUNS / "provenance" / name), f"Launcher provenance differs for {name}")


def verify(job_id: str, exit_sha256: str, requests: Path, manifest_sha: str) -> dict:
    """Return compact evidence only after accepting all three full replies per requested path."""
    require(__debug__, "Receipt verification requires Python assertions")
    requests = Path(requests).resolve(strict=True)
    manifest, data = load_requests(requests, manifest_sha)
    directory, status, request, actual, evidence, artifact = residual_summary.launcher(
        residual.JOBS, (job_id, exit_sha256), EXPERIMENT, MODULE, TAG)
    saved_requests = artifact("output/" + REQUEST_NAME)
    require(saved_requests.read_bytes() == data, "Dispatched blind requests differ")
    dispatched = Path(request["cmd"][-3])
    require(dispatched.is_absolute() and (requests == dispatched or requests == saved_requests.resolve()),
            "Expected the dispatched request path or its immutable launcher copy")
    check_launcher(request, job_id, dispatched, manifest_sha)
    check_snapshot(directory, read(artifact("snapshot.json")))
    panel, grouped = checked_design(manifest)
    _, host_sha = host_components()
    require(host_sha == runner.HOST_SHA, "Frozen B1 host changed")
    require(actual == protocol(manifest, manifest_sha, accelerated.proof(host_sha, residual.CAL_SHA)),
            "Replay protocol differs from the frozen design, inputs, host or graph")
    summary_path = artifact("output/summary.json")
    summary = read(summary_path)
    size, questions, completed = len(manifest["rows"]), len(grouped), len(manifest["rows"]) * REPEATS
    require(summary["schema"] == SCHEMA and summary["protocol_sha256"] == evidence["protocol_sha256"]
            and all(type(summary[k]) is int and summary[k] == n for k, n in
                    (("requests", size), ("questions", questions), ("repeats", completed)))
            and type(summary["mismatches"]) is int and 0 <= summary["mismatches"] <= completed
            and all(type(summary[k]) is int for k in ("peak_allocated", "peak_reserved"))
            and 0 < summary["peak_allocated"] <= summary["peak_reserved"]
            and type(status["rc"]) is int and type(status["peak"]) is int
            and type(status["seconds"]) in (int, float) and math.isfinite(status["seconds"]) and status["seconds"] > 0,
            "Invalid replay completion or accounting")
    check_stats(summary["graph"], completed, max(status["peak"], summary["peak_reserved"]))
    raw_spec = summary["artifact"]
    require(raw_spec.keys() == {"name", "sha256", "bytes"} and raw_spec["name"] == RAW_NAME
            and type(raw_spec["bytes"]) is int and raw_spec["bytes"] > 0 and is_digest(raw_spec["sha256"]),
            "Invalid raw replay artifact reference")
    raw_path = artifact("output/" + RAW_NAME)
    require(raw_path.stat().st_size == raw_spec["bytes"] and sha(raw_path) == raw_spec["sha256"],
            "Raw replay differs from the summary")
    with gzip.open(raw_path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream, object_pairs_hook=_pairs)
    checked, mismatches = check_results(raw, panel, grouped)
    require((checked, mismatches) == (completed, summary["mismatches"]), "Replay accounting differs from raw results")
    require(mismatches == 0, f"{job_id} produced {mismatches}/{checked} replies different from the initial answers")
    return evidence | dict(schema=SCHEMA, requests_sha256=manifest_sha, source_sha256=manifest["source_sha256"],
                           requests=size, questions=questions, repeats=checked, mismatches=mismatches,
                           summary_sha256=sha(summary_path), raw_sha256=raw_spec["sha256"],
                           engine_sha256=sha(Path(__file__)), graph_routes=summary["graph"]["routes"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("launch")
    start.add_argument("gpu", type=int, choices=range(8))
    entry = commands.add_parser("run")
    for p in (start, entry):
        p.add_argument("--requests", type=Path, required=True)
        p.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.action == "launch":
        return launch(args.gpu, args.requests, args.sha256)
    run(args.requests, args.sha256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
