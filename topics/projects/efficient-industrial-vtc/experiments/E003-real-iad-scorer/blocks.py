"""One sequential S0 experiment, with common stopping times and append-only decisions."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from s0.records import atomic_bytes, canonical, code_fingerprint, read_json, sha_file

HEADS = ("pointwise", "local", "global")
MIN_DROP = .005


def trend(epochs, end):
    """Use the same ten training epochs even when the metric winner was earlier."""
    tail = epochs[-10:]
    if [e["epoch"] for e in tail] != list(range(end-9,end+1)):
        raise ValueError("incomplete or non-consecutive training loss history")
    values = [e["train_loss"] for e in tail]
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid training loss")
    before = math.fsum(values[:5])/5
    after = math.fsum(values[5:])/5
    delta = (before-after)/before if before else None
    return dict(before=before,after=after,relative_drop=delta,
                trigger=before>0 and after <= before*(1-MIN_DROP))


def decision(end, observed, code):
    if end<20 or end%10 or set(observed)!=set(HEADS):
        raise ValueError("need three completed heads at one common endpoint")
    common = None
    rows = {}
    for head in HEADS:
        path,info,summary,sha = observed[head]
        ref = {k:info[k] for k in ("train","design","recipe","schedule_sha256","runtime",
                                   "code_sha256","positive_weight","training_census","start_step","final_step")}
        if common is not None and common!=ref:
            raise ValueError("training conditions changed between heads")
        common = ref
        start = 0 if end==20 else end-10
        if (info["head"]!=head or info["code_sha256"]!=code or info["adjustment_reason"] is not None
                or info["mode"]!=("train" if end==20 else "extension")
                or info["start_step"]!=256*start or info["final_step"]!=256*end
                or summary["outcome"]!="passed" or summary["last"]!=end
                or summary["schedule_sha256"]!=info["schedule_sha256"]
                or summary["final_step"]!=256*end or summary["start_step"]!=256*start
                or [r["epoch"] for r in summary["train_epochs"]]!=list(range(start+1,end+1))
                or [r["epoch"] for r in summary["epochs"]]!=(list(range(1,21)) if end==20 else [end])
                or summary["replayed_epochs"].get(str(end))!=summary["epochs"][-1]["validation"]["logits_sha256"]):
            raise ValueError(f"uncertified endpoint {head} at epoch {end}")
        rows[head] = dict(directory=str(path),summary_sha256=sha,run_sha256=summary["run_sha256"],
                          **trend(summary["train_epochs"],end))
    again = any(item["trigger"] for item in rows.values())
    return dict(epoch=end,heads=rows,relative_threshold=MIN_DROP,extend=again,
                next_epoch=end+10 if again else None,schedule_sha256=common["schedule_sha256"],
                source_sha256=code,controller_sha256=sha_file(Path(__file__)))


def save(path,value):
    if path.exists():
        if read_json(path)!=value:
            raise ValueError(f"existing record disagrees: {path}")
    else:
        atomic_bytes(path,canonical(value))


def collect(path, train, design, previous):
    """Use the SHA emitted on completion, before consuming any summary fields."""
    events = [read for read in (path/"events.jsonl").read_text().splitlines() if read.strip()]
    import json
    last = json.loads(events[-1])
    if last["event"]!="completed":
        raise ValueError(f"incomplete completion receipt: {path}")
    sha = last["summary_sha256"]
    summary = read_json(path/"summary.json",sha)
    info = read_json(path/"run.json",summary["run_sha256"])
    if info["train"]["sha256"]!=train or info["design"]["sha256"]!=design:
        raise ValueError("wrong input digests")
    if (previous is None)!=(info["parent"] is None):
        raise ValueError("unexpected continuation status")
    if previous and any(info["parent"][k]!=previous[k] for k in ("summary_sha256","directory","run_sha256")):
        raise ValueError("wrong predecessor")
    pointer = read_json(path/"latest.json")
    if (pointer["state_sha256"]!=summary["state_sha256"] or pointer["step"]!=summary["final_step"]
            or sha_file(path/"schedule.json")!=info["schedule_sha256"]
            or sha_file(path/"baselines.json")!=summary["baselines_sha256"]):
        raise ValueError("inconsistent input order, comparator or final state")
    for row in summary["epochs"]:
        for key,filename,field in (("model","file","sha256"),("validation","logits_file","logits_sha256")):
            item = row[key]
            if sha_file(path/item[filename])!=item[field]:
                raise ValueError("model or validation logits changed")
    return path,info,summary,sha


def run(opts):
    home = Path(os.environ["S0_RUNS"]).resolve()
    root = home/"formal"
    root.mkdir(exist_ok=opts.resume)
    src = code_fingerprint()
    save(root/"protocol.json",dict(train=opts.train,design=opts.design,code_sha256=src,
        minimum_drop=MIN_DROP,heads=list(HEADS),controller_sha256=sha_file(Path(__file__))))
    prior,end = None,20
    while True:
        observed = {}
        for head in HEADS:
            path = root/f"epoch-{end:03d}"/head
            predecessor = prior["heads"][head] if prior else None
            if code_fingerprint()!=src:
                raise RuntimeError("implementation changed during training")
            if not (path/"summary.json").exists():
                cmd = [sys.executable,"-B","-u","gpu_run.py",str(opts.gpu),"fit4096",
                       "--cache",str(home/"cache"),"--train-sha256",opts.train,
                       "--design-sha256",opts.design,"--kind",head,"--out",str(path)]
                if predecessor:
                    cmd += ["--extend-from",predecessor["directory"],
                            "--parent-summary-sha256",predecessor["summary_sha256"]]
                if opts.resume and (path/"run.json").exists():
                    cmd += ["--resume"]
                subprocess.run(cmd,check=True)
                # Let the NVML utilization window from this process clear before
                # a new lease. The following allocation still refuses busy GPUs.
                time.sleep(2)
            observed[head] = collect(path,opts.train,opts.design,predecessor)
            print("HEAD",head,end,observed[head][-1],flush=True)
        value = decision(end,observed,src)
        save(root/f"decision-{end:03d}.json",value)
        print("DECISION",canonical(value).decode(),flush=True)
        if not value["extend"]:
            save(root/"final.json",value)
            break
        prior,end = value,value["next_epoch"]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gpu",type=int,choices=range(7))
    p.add_argument("--train",required=True)
    p.add_argument("--design",required=True)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
