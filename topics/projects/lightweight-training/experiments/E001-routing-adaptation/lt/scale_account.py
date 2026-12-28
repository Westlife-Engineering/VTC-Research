"""Compact exposure and cost per training checkpoint after DScale selection has been frozen."""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path

from .locks import ROOT, digest
from .records import REGISTER, read
from .score_io import check

FIELDS = ("objects", "images", "rgb", "cameras", "ref_objects", "refs", "ref_files", "pairs",
          "qids", "semantic", "prompts", "route_views", "query_inputs", "visual_inputs",
          "routed_inputs", "events", "questions", "query_tokens", "ref_tokens", "packed", "padded")
BRANCHES = {3:6, 4:8, 5:6, 7:8, 8:8, 9:4}


def read_steps(job):
    run = job["run"]
    d = ROOT/"runs"/run
    registration = read(REGISTER/(run+".json"))
    proof = d/"evidence.json"
    check(registration["run_id"] == run and registration["action"] == "train" and
          any(x["uri"] == str(proof) and x["sha256"] == digest(proof)
              for x in registration["evidence"]), "missing registration")
    path = d/"updates.jsonl"
    check(digest(path) == job["files"][path.name] == read(proof)[path.name]["sha256"], "wrong trace")
    with path.open() as f:
        records = [json.loads(line) for line in f]
    check([r["step"] for r in records] == list(range(job["first"], job["last"]+1)), "wrong steps")
    check(isclose(registration["gpu_hours"]*3600, job["gpu_s"], abs_tol=1e-6), "GPU cost")
    return records


def group(label, branch, decision):
    summary, evidence = branch["summary"], branch["evidence"]
    steps = [r for seg in evidence["segments"] for r in read_steps(seg)]
    check(summary["label"] == label and summary["steps"] == len(steps) and steps, "wrong branch")
    end = int(summary["full_steps"])
    start = end-len(steps)
    check(start in (384, 672) and [r["step"] for r in steps] == list(range(start+1, end+1)),
          "step sequence")
    check(all(isfinite(r["seconds"]) and r["seconds"] > 0 and r["lr"] == summary["lr"]
              and isfinite(r["grad"]) and r["update_norm"] > 0 for r in steps), "invalid update")
    check(summary["full_nonzero_lr"] == end and summary["measured_changes"] == len(steps),
          "nonzero updates")
    check(isclose(summary["step_s"], sum(r["seconds"] for r in steps), abs_tol=1e-5),
          "update timing")
    check(isclose(summary["gpu_s"], sum(z["gpu_s"] for z in evidence["segments"]), abs_tol=1e-5),
          "job timing")
    pre_seconds = summary["full_step_s"]-summary["step_s"]
    shared = dict(label=label, arch=summary["arch"], trainable=summary["trainable"],
                  lr=summary["lr"], schedule=summary["schedule"], fork=start)
    for t in range(start, end+1, 96):
        c = evidence["prefixes"][str(t)]
        active = steps[:t-start]
        if t == end:
            check(all(c[k] == evidence["full_exposure"][k] for k in FIELDS), "final exposure")
        check(c["events"] == 8*t and c["questions"] == 24*t and
              c["query_tokens"] == c["questions"]*64 and c["ref_tokens"] == c["questions"]*16 and
              0 < c["objects"] <= c["images"] <= c["events"] and
              c["semantic"] <= c["qids"] <= c["questions"], "unexpected exposure")
        new_time = sum(r["seconds"] for r in active)
        yield dict(**shared, step=t, selected=int(t == decision), nonzero_lr=t, **{k:c[k] for k in FIELDS},
                   full_step_s=pre_seconds+new_time, suffix_step_s=new_time,
                   suffix_gpu_s=summary["gpu_s"] if t==end else None,
                   suffix_grad_mean=sum(r["grad"] for r in active)/len(active) if active else None,
                   suffix_update_length=sum(r["update_norm"] for r in active),
                   input_trace=c["input_trace"])


def audit(d, sha, study):
    check(d.parent == ROOT/"scores" and d == d.resolve() and digest(d/"summary.json") == sha,
          "input path or digest")
    meta = read(d/"summary.json")
    check(meta["stage"] == "select" and all(digest(d/k) == v for k, v in meta["outputs"].items())
          and {"branches.json", "decisions.csv"} <= set(meta["outputs"]), "selection evidence")
    with (d/"decisions.csv").open() as f:
        decisions = {(r["arch"],r["mode"]):int(r["step"]) for r in csv.DictReader(f)
                     if int(r["selected"]) == 1}
    jobs = {k:v for k,v in read(d/"branches.json").items() if k.startswith(f"DScale{study}-")}
    check(len(jobs) == BRANCHES[study], "expected training cells")
    output = []
    for name, item in sorted(jobs.items()):
        _, mode, arch = name.split("-")
        part = list(group(name, item, decisions[arch,mode]))
        check(sum(r["selected"] for r in part) == 1, "choice not in exposure table")
        output.extend(part)
    return output

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--study", required=True, choices=BRANCHES, type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = audit(a.selection, a.sha256, a.study)
    with a.out.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), digest(a.out), sum(r["suffix_gpu_s"] or 0 for r in rows)/3600)


if __name__ == "__main__":
    main()
