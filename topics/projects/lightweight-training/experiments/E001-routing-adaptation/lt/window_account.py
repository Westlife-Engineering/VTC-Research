"""Account for registered GPU41 processes overlapping the final six-hour E001 window."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import sys

from .dispatch import new, read
from .fit_choice import save
from .locks import ROOT, digest
from .records import RUNS, REGISTER
from .score_io import check

START = datetime.fromisoformat("2026-12-28T07:38:17+00:00")
STOP = START+timedelta(hours=6)
INDEX = REGISTER.parent/"runs.jsonl"
when = datetime.fromisoformat


def span(start,end,seconds):
    check(start<=end and abs((end-start).total_seconds()-seconds)<2 and
          0<seconds<1800,"time contract")
    check(START<=end<=STOP and start<STOP,"outside of authorized window")
    crossed=start<START
    within=min(seconds,(end-START).total_seconds()) if crossed else seconds
    return crossed,within


def verify(rec,folder):
    h=rec["hardware"]
    e=read(folder/"exit.json")
    req=read(folder/"request.json")
    c=read(folder/"config.json")
    check(rec["artifact_uri"]==str(folder) and read(REGISTER/(folder.name+".json"))==rec,
          "registration mismatch")
    check(rec["experiment_id"]=="E001" and h["host"]=="gpu41" and h["gpu"]==req["gpu"]==e["gpu"]
          and h["gpu"] in range(8) and req["state"]["uuid"]==h["uuid"] and
          h["device"]==req["state"]["name"]=="NVIDIA GeForce RTX 3090","wrong GPU")
    check(req["state"]["pids"]==[] and req["state"]["util"]<=5 and req["state"]["mem"]<500,"not idle")
    check(c["label"]==rec["label"] and c["action"]==rec["action"] and
          c["timeout_seconds"]<=1740 and req["config_sha256"]==rec["config_hash"]==digest(folder/"config.json")
          and rec["command"]==req["command"],"configuration mismatch")
    check(e["status"]==rec["status"] and math.isclose(e["gpu_hours"],e["seconds"]/3600)
          and math.isclose(e["gpu_hours"],rec["gpu_hours"],rel_tol=.0001),"cost mismatch")
    check(e["free_bytes"]>=30*(1<<30),"disk guard")
    evidence,=rec["evidence"]
    f=folder/"evidence.json"
    check(evidence["uri"]==str(f) and digest(f)==evidence["sha256"],"missing receipt")
    checks=read(f)
    for name in ("exit.json","request.json","config.json"):
        check(checks[name]["sha256"]==digest(folder/name),"stale "+name)
    crossed,within=span(when(req["at"]),when(e["at"]),e["seconds"])
    return dict(run=folder.name,label=rec["label"],family=c["label"].split("-",1)[0],
                action=c["action"],status=e["status"],gpu=e["gpu"],uuid=h["uuid"],
                start=req["at"],end=e["at"],crossed=int(crossed),seconds=e["seconds"],
                within_seconds=within,free_bytes=e["free_bytes"],receipt=evidence["sha256"])


def check_devices(rows):
    devices=defaultdict(list)
    labels={}
    for r in rows:
        check(labels.setdefault(r["gpu"],r["uuid"])==r["uuid"],"device changed")
        devices[r["gpu"]].append((when(r["start"]),when(r["end"])))
    check(len(labels)==len(set(labels.values())),"duplicate device")
    for ranges in devices.values():
        seq=sorted(ranges)
        check(all(a[1]<=b[0] for a,b in zip(seq,seq[1:])),"overlapping jobs")
    return len(labels)


def combine(rows,keys):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for key,group in sorted(groups.items()):
        issued=[r for r in group if not r["crossed"]]
        overlap=[r for r in group if r["crossed"]]
        yield dict(**dict(zip(keys,key)),issued=len(issued),already_running=len(overlap),
                   issued_gpu_h=math.fsum(r["seconds"] for r in issued)/3600,
                   partial_gpu_h=math.fsum(r["within_seconds"] for r in overlap)/3600,
                   total_gpu_h=math.fsum(r["within_seconds"] for r in group)/3600,
                   max_full_seconds=max(r["seconds"] for r in group),
                   min_exit_gib=min(r["free_bytes"] for r in group)/(1<<30))


def account(preview):
    source=digest(INDEX)
    entries=list(map(json.loads,INDEX.read_bytes().splitlines()))
    registry={r["run_id"]:r for r in entries}
    check(len(registry)==len(entries),"duplicate index")
    active=[]
    out=[]
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        if not (d/"request.json").is_file():
            if (d/"config.json").is_file() and not (d/"exit.json").exists():
                active.append(d.name)
            continue
        request=read(d/"request.json")
        if "gpu" not in request:
            continue
        if not (d/"exit.json").is_file():
            active.append(d.name)
            continue
        e=read(d/"exit.json")
        if "gpu" not in e or when(e["at"])<START:
            continue
        if d.name not in registry:
            active.append(d.name)
            continue
        out.append(verify(registry[d.name],d))
    check(preview or not active,"unfinished or unregistered GPU jobs")
    for rec in entries:
        if rec["action"]=="score" or rec["hardware"].get("gpu") is None:
            continue
        folder=RUNS/rec["run_id"]
        event=read(folder/"exit.json")
        if when(event["at"])>=START:
            check(any(r["run"]==rec["run_id"] for r in out),"registered process absent")
    check(digest(INDEX)==source,"changed register")
    n=check_devices(out)
    check(n==8,"unexpected card count")
    groups=list(combine(out,("action","status")))
    meta=dict(start=START.isoformat(),stop=STOP.isoformat(),through=max(x["end"] for x in out),
              preview=preview,pending=active,index=str(INDEX),index_sha256=source,registered=len(entries),
              gpus=n,overlap=len(out),by_action=groups,counts=dict(Counter(x["status"] for x in out)),
              issued_gpu_h=math.fsum(g["issued_gpu_h"] for g in groups),
              partial_gpu_h=math.fsum(g["partial_gpu_h"] for g in groups),
              longest=max(g["max_full_seconds"] for g in groups),
              min_exit_gib=min(g["min_exit_gib"] for g in groups))
    return meta,out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview",action="store_true")
    mode.add_argument("--out",type=Path)
    args=p.parse_args()
    meta,rows=account(args.preview)
    print(meta["through"],meta["counts"],meta["longest"],meta["min_exit_gib"])
    print(meta["issued_gpu_h"],meta["partial_gpu_h"],len(meta["pending"]))
    if not args.preview:
        d=args.out
        check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),"fresh output")
        d.mkdir()
        save(d,"runs",rows)
        save(d,"families",list(combine(rows,("family","action","status"))))
        save(d,"devices",list(combine(rows,("gpu",))))
        new(d/"summary.json",dict(**meta,command=sys.orig_argv,source=digest(Path(__file__)),
            outputs={p.name:digest(p) for p in d.iterdir()}))
        print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
