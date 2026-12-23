"""Generate reproducible E001 run records from closed job, queue and analysis receipts.

This program writes only into a new staging directory. Use after ivt.derive ledger.
The original request files are authoritative. No individual answers are exported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shutil

from .ledger import commandline, raw_uri, verify
from .interruption import receipt
from .spec import ANNOTATION, BASELINE, E1, ROOT, RUNS, TIMER_HASH, digest, put, read, sha

ENV = raw_uri(RUNS / "provenance/pip.freeze")
HERE = E1.relative_to(ROOT)
RECORDS = ("results/evidence/attempts.csv", "results/evidence/waves.csv")
HIST = "E006 timing " + TIMER_HASH
PUBLIC = "MMAD annotation " + ANNOTATION
DEV = "KSDD2 dev subset in " + sha(RUNS / "provenance/historical.json")
PREFIX = "source ./env.sh && "
CHANNELS = {
    "downstream": "qa", "agreement": "subset", "alarms": "alarms", "ledger": "evidence",
    "attention": "attention", "soft_cost": "bisection", "explore": "explore",
    "discrimination": "discrimination",
    "alarm_check": "alarm_check",
}
# Explicit allowlist. JSON files with individual answers and raw diagnostic rows never leave gpu41.
FILES = {
    "qa": ("quality", "contrasts", "joint", "margins", "sources", "categories", "readout", "alarm-shifts",
           "footprint", "selection-overlap", "region-coverage", "region-answers", "region-conditioned", "shards"),
    "subset": ("quality", "contrasts", "joint", "margins", "sources", "paired-quality", "agreement",
               "alarm-shifts", "cutoffs"),
    "alarms": ("binary", "binary-pairs", "binary-agreement"),
    "timing": ("timing", "segments", "directions", "projections", "matched-resize", "health", "timing-by-task",
               "health-sensitivity"),
    "cal": ("timing", "directions", "projections", "health"),
    "evidence": ("attempts", "waves", "retries"),
    "bisection": ("health", "overhead", "blocks"),
    "explore": ("formats", "paired-family"),
    "discrimination": ("ranking", "within-category", "auc-pairs"),
    "alarm_check": ("formats", "pairs", "shifts"),
    "attention": ("health", "timing", "directions", "switches", "differences", "timing-by-task",
                  "health-sensitivity"),
}


def proof(path):
    return dict(uri=raw_uri(path), sha256=sha(path), size_bytes=path.stat().st_size, retention="key",
                state="available")


def copy(src, dst, expected):
    if sha(src) != expected or dst.exists():
        raise ValueError(f"file changed or destination already used: {src} -> {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    assert sha(dst) == expected


def emit(out, folder, kind, status, cmd, parents, config, git, data, evaluator, hardware,
         seconds, gpu_hours, size, evidence, acceptance, *, sources=(), metrics=(), **metadata):
    record = dict(run_id=folder.name, experiment_id="E001", kind=kind, status=status, command=cmd,
                  parent_run_ids=sorted(set(parents)), config_hash=sha(config), git_commit=git,
                  model_revision=BASELINE, dataset_revision=data, evaluator_revision=evaluator,
                  hardware=hardware, environment=ENV, wall_seconds=round(seconds, 6),
                  gpu_hours=round(gpu_hours, 9), disk_bytes=size, artifact_uri=raw_uri(folder),
                  source_records=[str(HERE / p) for p in (*RECORDS, *sources)],
                  evidence=[proof(p) for p in evidence], acceptance=acceptance, **metadata)
    record["source_records"] = list(dict.fromkeys(record["source_records"]))
    if metrics:
        record["metrics"] = list(metrics)
    assert folder.name not in record["parent_run_ids"]
    put(out / "runs" / (folder.name + ".json"), record)
    return record


def standalone(out, row):
    folder = RUNS/"jobs"/row["job"]
    req, state = verify(folder)
    parents = [req["parent"]] if req.get("parent") else []
    name = req["mode"]
    pilot = req["tag"] == "calib-prefix3"
    assert (name == "timing" and pilot) or name == "smoke"
    info = dict(role="pilot only" if pilot else "development smoke", rc=state["rc"],
                excluded_from_all_metrics=True, rejected_lengths=row["rejected_lengths"])
    return emit(out, folder, "evaluation", "failed" if state["rc"] else "passed",
                PREFIX + "CUDA_VISIBLE_DEVICES=" + req["device"] + " IVT_GPU=" + req["device"] + " " +
                commandline(req["cmd"]), parents, folder/"request.json", req["git"], DEV,
                req["source"] + ":ivt." + name, "RTX 3090 " + req["device"], state["seconds"],
                state["seconds"]/3600, state["bytes"], [folder/"exit.json"], info,
                working_tree_hash=req["source"], snapshot_uri=raw_uri(folder/"snapshot.json"))


def dataset(spec):
    mode, *args = spec
    if mode == "bridge":
        return "unlabeled synthetic RGB, seed 42"
    if mode in ("quality", "cutoff") or (args and args[0].startswith("public")):
        return PUBLIC
    if args and args[0] == "legacy":
        return HIST
    return DEV


def wave(out, key, summary, rows, owners, earlier, calibration=None):
    folder = RUNS / "waves" / key
    req = read(folder/"requests.json")
    tasks, name = req["tasks"], req["name"]
    assert len(rows) == summary["jobs"]
    assert all(sha(folder/k) == v for k,v in summary["hashes"].items())
    parents = {owners[j] for j in summary["prior"]}
    if name in earlier:
        parents.add(earlier[name])
    earlier[name] = key
    if calibration and any(v[1:2] == ["legacy"] for v in tasks.values()):
        parents.add(calibration)
    modes = sorted({v[0] for v in tasks.values()})
    reject = sum(len(r["rejected_lengths"].split("|")) for r in rows if r["rejected_lengths"])
    status = ("failed" if summary["failed"] else
              "incomplete" if summary["pending"] or reject or summary.get("interrupted") else "passed")
    info = dict(label=name, assigned=summary["requested"], exited_ok=summary["completed"],
                pending=summary["pending"], failed=summary["failed"], health_rejected_lengths=reject,
                gpu_releases=summary["releases"])
    result_file = "result.json"
    supporting = []
    if summary.get("interrupted"):
        result_file = "interrupted.json"
        info.update(interrupted=summary["interrupted"], supervisor_rc=summary["supervisor_rc"],
                    child_rc="unknown", times="upper bounds for interrupted jobs")
        if key == "20261219T200012Z-gpu41-b0bf91e47422404b979514b62a0ade29":
            assert sum(str(r.get("no_inference_output")) == "True" for r in rows) == 3
            note = RUNS / "logs/mmad-handoff.log"
            assert sha(note) == "6ae745ad01b46a085f2f4084c5f52af801845db3dcb7e3e133890d27f2010f1d"
            supporting.append(note)
            info.update(handoff="reassigned before inference", completed_shards=summary["completed"])
    if name in ("kernels", "bridge"):
        info.update(role="engineering smoke", labeled_transfer_examples=0, qualification="unavailable")
    # Replay the explicit requests. Some are subsets of previous or split matrices.
    cmd = PREFIX + '"$PY" -B -u -m ivt.queue --gpus ' + ",".join(map(str, req["gpus"]))
    cmd += " --name " + name
    if name != "mmad":
        path = next((p for p in sorted((RUNS/"matrix").glob("*.json")) if read(p) == tasks), None)
        if path is None:
            # A resumed queue always skips earlier successes via successful(name).
            path = next(p for p in sorted((RUNS/"matrix").glob("*.json"))
                        if {k:v for k,v in read(p).items() if k not in req["prior"]} == tasks)
        cmd += ' --tasks "$IVT_RUNS/matrix/' + path.name + '" --retries 0'
    else:
        original = sorted(int(v[1]) for v in tasks.values())
        assert sorted(f"mmad-{j:03d}" for j in range(original[0],original[-1]+1)
                      if f"mmad-{j:03d}" not in req["prior"]) == sorted(tasks)
        if min(original) != 0 or max(original) != 95:
            cmd += f" --range {min(original)} {max(original)+1}"
    commits = sorted({r["git"] for r in rows})
    if rows:
        first = min(rows, key=lambda r:r["start"])
    else:
        # No assigned card passed the idle test, so no inference was attempted.
        assert summary["pending"] and not summary["completed"] and summary["releases"]
        first = {"git":req["queue_git"]}
        info.update(no_inference=True, commit_scope="scheduler only")
    digest_jobs = digest({r["job"]:r["source"] for r in rows})
    exit_map = digest({r["job"]:r["exit_sha256"] for r in rows})
    return emit(out, folder, "inference" if "quality" in modes else "evaluation", status,
                cmd, parents, folder/"requests.json", first["git"], sorted({dataset(v) for v in tasks.values()}),
                "ivt." + "/".join(modes) + " per-job hashes in attempts.csv", "gpu41 RTX 3090 " +
                ",".join(map(str, req["gpus"])), summary["wall_seconds"], summary["seconds"]/3600,
                summary["disk_bytes"], [folder/p for p in ("requests.json","events.jsonl",result_file)] + supporting,
                info, git_commits=commits, exit_map_sha256=exit_map,
                **(dict(working_tree_hash=digest_jobs,
                        snapshot_uri=raw_uri(RUNS/"jobs") + "/{job}/snapshot.json") if rows else {}))


def lines(path):
    with path.open(newline="") as io:
        yield from csv.DictReader(io)


def metrics(path, channel):
    """Keep the run index small. Detail tables include all contrasts and all systems."""
    if channel not in ("qa", "timing"):
        return
    filename = "quality.csv" if channel == "qa" else "timing.csv"
    for row in lines(path / filename):
        if row["projection"] != "last":
            continue
        if channel == "qa":
            yield dict(name="seven-task macro", value=float(row["mean"]), task="MMAD", split="all",
                       arm=row["arm"], unit="percent", source="results/qa/quality.csv")
        elif row["dataset"] == "public" and row["fixed"] == "0":
            yield dict(name="candidate / own Full P50", value=float(row["ratio"]), task="MMAD",
                       split="timing subset", arm=row["arm"], unit="ratio", source="results/timing/timing.csv")


def channel(req):
    if req["module"] != "tables":
        return CHANNELS[req["module"]]
    return "cal" if req["inputs"] == ["cal"] else "timing"


def inputs_for(req, label, buckets):
    parents = set()
    if req.get("parent"):
        parents.add(req["parent"])
    if label == "subset":
        parents.update(req["inputs"])
    if label in ("cal", "timing"):
        keys = req["inputs"]
    elif label == "subset":
        keys = ("primary","historical","soft","aspect","cutoff")
    elif label == "alarms":
        keys = ("legacy",)
    elif label == "alarm_check":
        keys = ("legacy",)
        parents.update(req["inputs"])
    elif label in ("explore","discrimination"):
        keys = ("mmad",)
        parents.update(req["inputs"])
    elif label == "qa":
        keys = ("mmad",)
    elif label == "attention":
        keys = ("primary", "implicit", "kernel")
        parents.update(req["inputs"])
    elif label == "bisection":
        keys = ("bisection","cutoff")
    else:
        keys = tuple(buckets)
    for key in keys:
        parents.update(buckets[key])
    return parents


def analysis(out, path, buckets, calibration, selected):
    req, state = verify(path)
    label = channel(req)
    parents = inputs_for(req, label, buckets)
    if label in ("alarms", "timing"):
        parents.add(calibration)
    sources = []
    info = dict(table_group=label, rc=state["rc"], joint_qualification="unavailable")
    if label in ("explore","discrimination"):
        info.update(role="post-score diagnostics", projection="last")
    if label == "alarm_check":
        info.update(role="post-score check of period and historical operating points")
    evidence = [path/"exit.json"]
    if not state["rc"]:
        assert label not in selected, f"unaccounted analysis repeat {path}"
        selected[label] = path.name
        for stem in FILES[label]:
            file = stem + ".csv"
            copy(path/"output"/file, out/label/file, state["files"]["output/"+file][1])
            sources.append("results/" + label + "/" + file)
        if label == "cal":
            locked = RUNS/"matrix/scales.json"
            assert "Calibration lock " + sha(locked) in (path/"output.log").read_text()
            copy(locked, out/label/locked.name, sha(locked))
            evidence.append(locked)
            sources.append("results/cal/" + locked.name)
    data = {"qa": PUBLIC, "subset": PUBLIC, "alarms": HIST, "alarm_check": HIST, "cal": DEV,
            "attention": PUBLIC, "bisection": PUBLIC, "explore": PUBLIC,
            "discrimination": PUBLIC}.get(label, [PUBLIC,HIST,DEV])
    return emit(out, path, "analysis" if label == "evidence" else "score-only",
                "failed" if state["rc"] else "passed", PREFIX + "CUDA_VISIBLE_DEVICES= " +
                commandline(req["cmd"]), parents, path/"request.json", req["git"], data,
                req["source"] + ":ivt." + req["module"], "gpu41 CPU 121-123, CUDA disabled",
                state["seconds"], 0, state["bytes"], evidence, info, sources=sources,
                metrics=list(metrics(out/label, label)) if not state["rc"] else [],
                working_tree_hash=req["source"], snapshot_uri=raw_uri(path/"snapshot.json"))


def registry(out, ledger):
    from .evidence import index, roots
    assert not out.exists()
    path = RUNS/"analysis"/ledger
    req, state = verify(path)
    assert req["module"] == "ledger" and state["rc"] == 0
    evidence = read(path/"output/evidence-map.json")
    waves, owners = evidence["waves"], evidence["owners"]
    assert not evidence["calibration_only"]
    assert set(waves) == {d.name for d in (RUNS/"waves").iterdir()}
    assert set(owners) == {d.name for d in (RUNS/"jobs").iterdir()}
    attempts = list(lines(path/"output/attempts.csv"))
    assert len(attempts) == len(owners) and {r["job"] for r in attempts} == set(owners)
    analyses = sorted((RUNS/"analysis").iterdir())
    calibration, = [p.name for p in analyses if channel(read(p/"request.json")) == "cal"
                    and read(p/"exit.json")["rc"] == 0]
    seen, per_wave, buckets = {}, defaultdict(list), defaultdict(set)
    records, chosen = {}, {}
    for row in attempts:
        key = row["wave"]
        assert row["exit_sha256"] == sha(receipt(RUNS/"jobs"/row["job"]))
        assert owners[row["job"]] == (key or row["job"])
        if not key:
            rec = standalone(out, row)
            records[rec["run_id"]] = rec
            buckets["diagnostics"].add(rec["run_id"])
            continue
        per_wave[key].append(row)
        mode, tag = row["mode"], roots(row["tag"])
        family = index()[tag][0] if mode in ("timing", "ablate", "implicit", "bisection") else (
            "mmad" if mode == "quality" else mode)
        buckets[family].add(key)
    for key, info in sorted(waves.items()):
        rec = wave(out, key, info, per_wave[key], owners, seen, calibration)
        records[key] = rec
    for p in analyses:
        records[p.name] = analysis(out, p, buckets, calibration, chosen)
    assert set(chosen) == set(FILES), chosen
    for rec in records.values():
        assert set(rec["parent_run_ids"]) <= records.keys()
    print("Verified", len(records), "runs and", len(attempts), "processes")
    print("Tables", chosen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("ledger")
    args = p.parse_args()
    registry(args.out, args.ledger)
