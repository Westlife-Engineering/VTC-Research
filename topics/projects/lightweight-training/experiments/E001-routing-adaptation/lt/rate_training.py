"""A7. CPU-only training receipts, paired input checks and actual optimizer costs."""
import argparse
import ast
import csv
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from . import fit_training as base
from .exposure_audit import expect, read
from .locks import ROOT, digest
from .pretrain_summary import chain
from .records import EXP, REGISTER, RUNS, new
from .score_io import check
from .tune_prefix import state_hash

SPEC = "configs/a7-train.json"
SPEC_SHA = "9f73098d840a1095666049ef6e9f2726ad0910da24d1b90b80628e793e45ec40"
AUDIT_SHA = "20ad05bfbb8e4e6dde3957228388ef4d7a3995717d187d378c711a0ff255b307"
STREAM = "21ee57f72c62049b219d95c040b653bf321e6c9d14c66a308134ebf578813db4"
RATES = {"slow": 5e-5, "fast": 2e-4}
CANDIDATES = (96, 192, 384)


@lru_cache(None)
def audit(lr):
    """Use a private instance of the pinned A6 verifier. Its LR is a module constant."""
    check(lr in (*RATES.values(), 1e-4) and digest(base.__file__) == AUDIT_SHA, "rate or verifier")
    spec = importlib.util.spec_from_file_location("lt._rate_audit", base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LR = lr
    return module


def roster():
    check(digest(EXP/SPEC) == SPEC_SHA, "A7 config")
    spec = read(EXP/SPEC)
    parents, jobs = {}, {}
    for job in spec["jobs"]:
        label, arch = job["label"], job["arch"]
        prefix, rate, suffix = label.split("-")
        check(prefix == "A7" and arch == suffix and arch in base.PARAMS and label not in jobs, "job label")
        expect(job, epochs=1, lr=RATES[rate], panels=["a2_original_3072"])
        a1, long = job["parents"]
        for name, rid in [("A1-"+arch, a1), ("A2-original" if arch=="m512" else "A6-original-"+arch, long)]:
            check(parents.setdefault(name, rid) == rid, "different parents")
        jobs[label] = dict(spec["common"], **job)
    check(len(jobs) == len(parents) == 8, "grid size")
    return parents, jobs


def assigned(ids, jobs):
    out = {}
    for rid in ids:
        check(re.fullmatch(r"\d{8}T\d{6}Z-gpu41-[0-9a-f]{32}", rid), "training ID")
        card = read(REGISTER/(rid+".json"))
        expect(card, action="train", status="passed", run_id=rid)
        label = card["label"]
        check(label in jobs and label not in out, "unexpected or duplicate training")
        out[label] = rid
    check(out.keys() == jobs.keys(), "incomplete A7")
    return out


@lru_cache(None)
def check_training_code(src):
    # Pin the actual AdamW path, allowing changes to unrelated worker branches.
    hashes = {
        "train": "77a5a92c66b1b753777aec56dab9212b45e30851884722fe594e113e927a4da5",
        "optimizer": "ef2f25903e4c7b2957e4d0d852d2865cff3d8568cac9e3e0f7168c727b0b3379",
        "task_ce": "b1cd922a0b84666ff7d145684dd51c440334ba6aeefd7ce468f0ab0ad164cbf8",
    }
    for name, expected in hashes.items():
        path = src/"lt"/("learn.py" if name == "train" else "worker.py")
        node, = [n for n in ast.parse(path.read_bytes()).body if getattr(n, "name", None) == name]
        check(sha256(ast.dump(node).encode()).hexdigest() == expected, "A6 training code changed "+name)


def validate_job(c, job):
    expect(c, **{k:v for k,v in job.items() if k != "parents"})
    expected = set(job["parents"])
    if "resume" in c:
        expected.add(Path(c["resume"]).parent.name)
    check(set(c["parents"]) == expected and len(c["parents"]) == len(expected), "training parents")
    src = Path(c["source_dir"])
    check(digest(src/SPEC) == read(src/"sha256.json")[SPEC] == SPEC_SHA, "snapshot config")
    check_training_code(src)
    expect(c, timeout_seconds=1740)
    check(0 < c["soft_limit"] <= 1580, "soft limit")


def costs(label, report, steps, job):
    totals = dict(process_s=0., worker_s=0., optimizer_s=0., cache_hits=0, cache_writes=0)
    first = 0
    for rec in report["runs"]:
        folder = RUNS/rec["run"]
        end = read(folder/"exit.json")
        if job:
            expect(rec, cache_hits=16*(rec["step"]-first), cache_writes=0)
        expect(read(REGISTER/(folder.name+".json")), gpu_hours=end["seconds"]/3600)
        check(0 < rec["optimizer_s"] < rec["wall_s"] <= end["seconds"] < 1800, "process times")
        # Update completion includes worker startup but precedes the save at that step.
        elapsed = [json.loads(line)["elapsed"] for line in (folder/"updates.jsonl").read_bytes().splitlines()]
        previous = 0.
        for s, seconds in zip(steps[first:rec["step"]], elapsed, strict=True):
            check(previous < seconds <= rec["wall_s"], "cumulative update time")
            s.update(run=folder.name, through_update_s=totals["process_s"]+seconds)
            previous = seconds
        totals["process_s"] += end["seconds"]
        totals["worker_s"] += rec["wall_s"]
        for k in ("optimizer_s", "cache_hits", "cache_writes"):
            totals[k] += rec[k]
        first = rec["step"]
    return dict(label=label, arch=report["arch"], lr=steps[0]["lr"], steps=first,
                trainable=base.PARAMS[report["arch"]], **totals, gpu_hours=totals["process_s"]/3600,
                peak_bytes=max(r["peak_bytes"] for r in report["runs"]),
                init=report["saved"][0]["weights"], first_ce=steps[0]["ce"],
                first_grad=steps[0]["grad"], first_up=steps[0]["up"], first_down=steps[0]["down"])


def exposures(steps, stream, rows):
    check(len(steps)*8 == len(rows) == len(stream), "exposure count")
    for j, u in enumerate(steps):
        check(u["step"] == j+1, "update number")
        batch = stream[8*j:8*j+8]
        groups = []
        for i, item in enumerate(batch, 8*j):
            row = rows[i]
            check(item == base.presentation(row, i, 0, base.ROUTES[i%3]), "training item")
            groups.append(row["group_id"])
        u.update(groups=" ".join(groups), views=" ".join(v["view_id"] for v in batch),
                 routes=" ".join(v["route"] for v in batch), batch_sha256=state_hash(batch))


def compare_rate(center, other):
    for key in ("arch", "inputs", "stream", "label_counts", "first_ce", "first_gradients"):
        check(center[key] == other[key], "cross-rate "+key)
    check(center["saved"][0]["weights"] == other["saved"][0]["weights"], "initial weights")
    for s in CANDIDATES:
        check(center["saved"][s]["weights"] != other["saved"][s]["weights"], "unchanged rate arm")


def inspect(label, rid, panels, job=None):
    d = RUNS/rid
    arch, mode = base.cases(False)[label] if job is None else (job["arch"], "original")
    lr = 1e-4 if job is None else job["lr"]
    verifier = audit(lr)
    if job:
        for part in chain(d):
            validate_job(read(part/"config.json"), job)
    report, steps, segments = verifier.inspect_run(d, label, arch, mode, panels)
    if mode == "original":
        check(report["stream"] == STREAM, "original stream")
    report["first_gradients"] = {k:steps[0][k] for k in ("ce", "grad", "up", "down")}
    report["cost"] = costs(label, report, steps, job)
    exposures(steps, read(d/"stream.json"), panels[report["panel"]])
    return report, steps, [s for s in segments if s["presentations"] == 768]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight", action="store_true")
    g.add_argument("--runs", nargs=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(out.parent == (ROOT/"scores").resolve() and not out.exists(), "new scores directory")
    check(digest(ROOT/"provenance/model.json") == base.HOST and
          digest(ROOT/"provenance/pip.freeze") == base.ENV, "host/environment")
    parents, jobs = roster()
    check_training_code(EXP)
    target = {} if args.preflight else assigned(args.runs, jobs)
    panels = base.training()
    for name, job in jobs.items():
        arch = job["arch"]
        parent = read(RUNS/job["parents"][1]/"config.json")
        planned = dict(parent, **job)
        audit(job["lr"]).config(planned, name, arch, "original")
    reports, steps, segments = {}, [], []
    for name, rid in {**parents, **target}.items():
        print("verifying", name, rid, flush=True)
        reports[name], st, sg = inspect(name, rid, panels, jobs.get(name))
        steps.extend(st)
        segments.extend(sg)
    base.compare({k:reports[k] for k in parents})
    for name in target:
        arch = jobs[name]["arch"]
        center = "A2-original" if arch == "m512" else "A6-original-"+arch
        compare_rate(reports[center], reports[name])
        if name.startswith("A7-fast-"):
            compare_rate(reports[name], reports["A7-slow-"+arch])
    rows = [v["cost"] for v in reports.values()]
    hours = {k:sum(r["gpu_hours"] for r in rows if r["label"].startswith(prefix))
             for k,prefix in [("A1", "A1-"), ("center", ("A2-", "A6-")), ("new", "A7-")]}
    out.mkdir()
    outputs = {}
    for file, data in [("costs.csv", rows), ("steps.csv", steps), ("segments.csv", segments)]:
        with (out/file).open("x", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        outputs[file] = digest(out/file)
    new(out/"summary.json", dict(preflight=args.preflight, runs=reports, gpu_hours=hours, argv=sys.argv,
                                 script=digest(__file__), audit=AUDIT_SHA, config=SPEC_SHA, model=base.HOST,
                                 env=base.ENV, manifests={n:base.LOCKS[n] for n in panels}, outputs=outputs))
    print("verified", len(reports), "trajectories", hours, out, digest(out/"summary.json"))


if __name__ == "__main__":
    main()
