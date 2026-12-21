"""Reconcile two locked S0 scoring diagnostics and retain only grouped timings."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory

import numpy as np

from ivt.spec import E1, ROOT, RUNS, digest, put, read, sha
from real_eval import job, s0_cost as launch
from s0.records import canonical, code_fingerprint, sha_bytes
import s0_registry as reg
import score_cost as cost
from score_cost import require


HERE = Path(__file__).resolve().parent
RUN_IDS = (
    ("20261221T132156Z-gpu41-0fec06b9094748109cf7a5c7315a51d6",
     "96c70a847892ac9d5d8a9b8fd0b5e3a119b2ad1520e9accb3a9ca72af0f2b021"),
    ("20261221T132245Z-gpu41-8248a2261ba8485790f062d8277b0945",
     "fb0bf5f38d6b4a18ea20c8b8f943ede77a821c4506a5a2f22d8fa968b95b715f"),
)
MONITOR_BITS = 8 | 32 | 64 | 128


def bind(run_id, pin, final, ids):
    root = launch.JOBS/run_id
    require(sha(root/"exit.json") == pin, "Unexpected exit record")
    status = read(root/"exit.json")
    require(status["rc"] == 0 and not status["conflict"] and status["run_id"] == run_id, "Incomplete job")
    names = {"monitor.csv", "output.log", "output/protocol.json", "output/timings.csv", "request.json",
             "snapshot.json", "tracked.diff"}
    require(set(status["files"]) == names, "Unexpected outputs")
    for name, spec in status["files"].items():
        file = root/name
        require([file.stat().st_size, sha(file)] == spec, f"Changed {name}")
    req = read(root/"request.json")
    snap = read(root/"snapshot.json")
    require(req["run_id"] == run_id and req["experiment"] == launch.EXPERIMENT and req["module"] == launch.MODULE
            and req["tag"] == launch.TAG and req["cmd"][-3:] == ["-m", launch.MODULE, "measure"]
            and req["source"] == digest(snap) and req["cwd"] == str(E1), "Launcher metadata differs")
    sources = [Path(f.__file__) for f in (cost, job, launch)]
    sources.extend((HERE/"s0").glob("*.py"))
    for path in sources:
        name = str(path.resolve().relative_to(ROOT))
        require(snap[name] == sha(path) == sha(root/"source"/name), "Scoring code differs from launch")
    for name in ("pip.freeze", "assets.json", "s2prune.diff"):
        require(snap[name] == sha(RUNS/"provenance"/name), "Changed environment")
    p = read(root/"output/protocol.json")
    require((p["schema"], p["seed"], p["epoch"], p["views"], p["batch_size"], p["rounds"],
             p["warmup_views_per_round"]) == (cost.SCHEMA, 42, 4, 512, 1, 2, 24)
            and p["grid"] == [24, 24] and p["width"] == 3584
            and (p["merger_dtype"], p["head_dtype"]) == ("bfloat16", "float32")
            and p["model_revision"] == cost.MODEL_REVISION and p["dataset_revision"] == cost.DATASET_REVISION
            and p["data_lock_sha256"] == cost.DATA and p["design"]["sha256"] == cost.DESIGN
            and p["source_sha256"] == sha(Path(cost.__file__)) and p["s0_source_sha256"] == code_fingerprint()
            and p["final_sha256"] == cost.FINAL and p["view_order_sha256"] == sha_bytes(canonical(ids))
            and p["visible_devices"] == req["device"] and p["host"] == "gpu41" and not p["runtime"]["tf32"]
            and p["runtime"]["model"] == "NVIDIA GeForce RTX 3090", "Wrong scoring protocol")
    for head in cost.HEADS:
        check = p["exact_b1_verification"][head]
        winner = final["heads"][head]["validation_best"]
        require(winner["epoch"] == 4 and all(p["checkpoints"][head][k] == v for k, v in winner.items())
                and (check["views"], check["scores_per_view"]) == (512, 576)
                and reg.SHA256.fullmatch(check["original_sha256"])
                and check["original_sha256"] == check["decomposed_sha256"], "Mismatched decomposition")
    path = root/"output/timings.csv"
    require(p["timings"] == dict(file=path.name, rows=3072, sha256=sha(path)), "Missing timing file")
    with (root/"monitor.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(samples and not any(int(s["other"]) for s in samples)
            and max(int(s["bytes"]) for s in samples) == status["peak"], "Device conflict or monitoring gap")
    monitor = dict(samples=len(samples), peak_bytes=status["peak"], peak_temperature=status["temperature"],
                   reasons=dict(Counter(s["reasons"] for s in samples)),
                   flagged=sum(bool(int(s["reasons"]) & MONITOR_BITS) for s in samples))
    with path.open(newline="") as stream:
        table = csv.DictReader(stream)
        require(tuple(table.fieldnames) == cost.TIMING_FIELDS, "Invalid format")
        by_head = parse(table, ids)
    return root, status, req, p, monitor, by_head


def parse(rows, ids):
    expected = ((r, n, ids[n], h, pos) for r in (1, 2) for n, order in cost.measurement_order(r, len(ids))
                for pos, h in enumerate(order, start=1))
    heads = {h: [] for h in cost.HEADS}
    for row, (r, n, view, h, pos) in zip(rows, expected, strict=True):
        require((row["round"], row["view_index"], row["view_id"], row["head"], row["head_order"]) ==
                (str(r), str(n), view, h, str(pos)), "Reordered sample")
        values = {"wall": int(row["wall_full_ns"])/1000}
        for part in ("full", *cost.SEGMENTS):
            value = row[f"cuda_{part}_ms"]
            if h == "pointwise" and part == "aggregate_concat":
                require(value == "", "No pointwise residual")
                continue
            values["cuda_"+part] = float(value)*1000
        require(all(np.isfinite(v) and v >= 0 for v in values.values()) and min(values["cuda_full"], values["wall"]) > 0,
                "Invalid timing value")
        heads[h].append(values)
    return heads


def summaries(run_id, heads):
    for head, values in heads.items():
        for phase, scope in (("pooled", slice(None)), ("forward", slice(512)), ("reverse", slice(512, None))):
            for metric in values[0]:
                samples = np.array([v[metric] for v in values[scope]])
                intervals = [(metric, samples)]
                if metric in ("wall", "cuda_full") and head != "pointwise":
                    control = np.array([v[metric] for v in heads["pointwise"][scope]])
                    intervals.append((metric+"_minus_pointwise", samples-control))
                for label, x in intervals:
                    q = np.percentile(x, [5, 25, 50, 75, 95], method="linear")
                    yield dict(run_id=run_id, phase=phase, head=head, metric=label,
                               n=len(x), unit="us", mean=x.mean(), p05=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4])


def record(root, status, req, p, monitor, parents):
    command = shlex.join(["env", f"REAL_OUTPUT={root/'output'}", f"IVT_GPU={req['device']}",
                          f"CUDA_VISIBLE_DEVICES={req['device']}", *req["cmd"]])
    files = [root/"exit.json", *(root/k for k in sorted(status["files"])),
             *(RUNS/"provenance"/f for f in ("pip.freeze", "assets.json", "s2prune.diff"))]
    result = dict(run_id=root.name, experiment_id="E003", kind="evaluation", status="passed",
                  git_commit=req["git"], working_tree_hash=req["source"], snapshot_uri=reg.uri(root/"snapshot.json"),
                  config_hash=sha(root/"request.json"), command=f"cd {shlex.quote(req['cwd'])} && {command}",
                  artifact_uri=reg.uri(root), model_revision=p["model_revision"], dataset_revision=p["dataset_revision"],
                  evaluator_revision=f"{reg.EXPERIMENT}/score_cost.py sha256:{p['source_sha256']}",
                  hardware=f"gpu41 RTX 3090 GPU {req['index']} {req['device']}",
                  environment=reg.uri(RUNS/"provenance/pip.freeze"), wall_seconds=status["seconds"],
                  gpu_hours=status["seconds"]/3600, source_records=[str(reg.EXPERIMENT/"SCORE-COST.md")],
                  parent_run_ids=parents, evidence=[reg.proof(f, f.read_bytes()) for f in files], metrics=[],
                  acceptance=dict(stage="score-cost", outcome="complete", exit_code=status["rc"], monitor=monitor,
                                  device_conflict=status["conflict"], epoch=4, views=512, batch_size=1,
                                  scope="cached B1 scoring only, no ranking, host or online speedup"))
    reg.verify_run(Path(root.name+".json"), result, "E003", ROOT)
    return result


def release(out):
    require(not out.exists() and not out.is_symlink(), "Expected a new output")
    home = RUNS/"E003/real-s0"
    final = cost.read_json(home/"formal/final.json", cost.FINAL)
    ids = cost.read_json(home/"cache/design/index.json", cost.DESIGN)["metadata"]["ids"]
    require(len(set(ids)) == len(ids) == 512, "Unexpected validation views")
    parents = [final["replay"]["job"]]
    with (HERE/"results/s0-registry/jobs.csv").open(newline="") as stream:
        training = list(csv.DictReader(stream))
    for h in cost.HEADS:
        best = final["heads"][h]["validation_best"]
        matches = [r["run_id"] for r in training if r["fit_run_sha256"] == best["run_sha256"]
                   and r["status"] == "passed" and r["arm"] == h]
        require(len(matches) == 1, "Missing or ambiguous training parent")
        parents.extend(matches)
    require(all(read(HERE/"results/runs"/(job_id+".json"))["status"] == "passed" for job_id in parents),
            "Missing training or verification record")
    records, pooled, details, shared = [], [], {}, None
    for rid, pin in RUN_IDS:
        root, status, req, p, monitor, heads = bind(rid, pin, final, ids)
        identity = {key: value for key, value in p.items() if key not in {"timings", "peak_memory"}}
        require(shared is None or identity == shared, "Different inputs, device or B1 verification")
        shared = identity
        records.append(record(root, status, req, p, monitor, parents))
        pooled.extend(summaries(rid, heads))
        details[rid] = dict(exit_sha256=pin, protocol_sha256=sha(root/"output/protocol.json"),
                            samples=p["timings"], seconds=status["seconds"], peak=p["peak_memory"], monitor=monitor)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"release"
        stage.mkdir()
        for obj in records:
            put(stage/(obj["run_id"]+".json"), obj)
        table = stage/"costs.csv"
        with table.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pooled[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(pooled)
        put(stage/"evidence.json", dict(schema="e003-score-cost-readout-v1", scope=shared["scope"], runs=details,
            cache=shared["design"], input_order_sha256=shared["view_order_sha256"], final_sha256=cost.FINAL,
            checkpoints={h: {"model_sha256": c["model_sha256"], **c["analytic_cost"]}
                         for h, c in shared["checkpoints"].items()},
            b1=shared["exact_b1_verification"], code=sha(Path(__file__)), measurement=shared["source_sha256"],
            files={table.name: dict(rows=len(pooled), sha256=sha(table), bytes=table.stat().st_size)}))
        stage.rename(out)
    print(sha(out/"evidence.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    release(parser.parse_args().out)
