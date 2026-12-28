"""E001 A2. Verify actual training histories, including completed continuations, before comparisons."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .continuation import inputs,protocol
from .locks import digest
from .records import REGISTER,RUNS,labels,read

NAMES=("original","random","repeat","stratrepeat","stratified","wide","global","div","wide16","full")


def chain(d):
    later=[]
    while True:
        assert d not in later and d.parent==RUNS
        later.append(d)
        c=read(d/"config.json")
        if "resume" not in c:
            return later[::-1]
        parent=Path(c["resume"])
        assert digest(parent)==c["resume_sha256"] and parent.parent.name in c["parents"]
        d=parent.parent


def load(d):
    config=read(d/"config.json")
    full=read(d/"stream.json")
    start=0
    steps=[]
    receipts=[]
    snapshots={}
    duration=0.
    peak=0
    last=None
    for source in chain(d):
        rec=read(REGISTER/(source.name+".json"))
        ledger=read(source/"evidence.json")
        assert rec["evidence"][0]["sha256"]==digest(source/"evidence.json")
        for f in ("config.json","stream.json","stdout.log","result.json","exit.json","inputs.jsonl.gz","updates.jsonl"):
            assert ledger[f]["sha256"]==digest(source/f)
        c=read(source/"config.json")
        assert protocol(c)==protocol(config) and full==read(source/"stream.json")
        e=read(source/"exit.json")
        assert e["status"]==rec["status"]==("passed" if source==d else "incomplete")
        r=read(source/"result.json")
        assert r["stream"]==digest(source/"stream.json") and r["initial_step"]==start
        if last:
            evidence=read(source/"continuation.json")
            assert evidence["parent"]==receipts[-1] and evidence["model"]==last["model_hash"]
            assert evidence["step"]==start and all(evidence["checks"].values()) and len(evidence["checks"])==7
        summary=inputs(source,c,full,start,r["step"])
        assert summary["routes"]==r["training_routes"]
        for line in (source/"stdout.log").read_text().splitlines():
            if line.startswith('{"saved"'):
                item=json.loads(line)
                k=int(item["saved"].split("-")[1].split(".")[0])
                assert item["sha256"]==ledger[item["saved"]]["sha256"]==digest(source/item["saved"])
                assert snapshots.setdefault(k,item["model"])==item["model"]
        assert snapshots[r["step"]]==r["model_hash"]
        start=r["step"]
        receipts.append(source.name)
        steps.extend(json.loads(line) for line in (source/"updates.jsonl").read_text().splitlines())
        duration+=r["wall_s"]
        peak=max(peak,r["peak_bytes"])
        last=r
    assert start==len(steps)==len(full)//8==r["total_steps"]
    return full,snapshots,steps,receipts,duration,peak


def summary(labels_in):
    streams={}
    checkpoints={}
    output=[]
    names=list(labels_in)
    for label,d in zip(names,labels(*names),strict=True):
        stream,saved,updates,parts,seconds,peak=load(d)
        assert len(stream) in (768,3072)
        checkpoint_ids=list(range(0,len(updates)+1,96))
        assert set(checkpoint_ids)<=saved.keys()
        streams[label]=stream
        checkpoints[label]=saved
        final=Counter(x["route"] for x in stream)
        for n in checkpoint_ids[1:]:
            segment=stream[(n-96)*8:n*8]
            u=updates[n-96:n]
            assert all(x["lr"]==.0001 and np.isfinite(x["grad"]) for x in u)
            counts=Counter(x["route"] for x in segment)
            assert counts==Counter({k:768//len(final) for k in final})
            output.append(dict(label=label,step=n,queries_seen=len({x["view_id"] for x in stream[:n*8]}),
                               presentations=n*8,k=segment[0]["k"],routes="/".join(final),
                               ce_quarter=round(float(np.mean([v["ce"] for v in u])),7),
                               optimizer_seconds=round(sum(v["seconds"] for v in u),3),
                               peak_gib=round(peak/2**30,4),all_wall_s=round(seconds,3),
                               weights=saved[n],runs=" ".join(parts)))
    assert len({snapshots[0] for snapshots in checkpoints.values()})==1
    for left,right in (("A1-m512","A2-original"),("A2-original","A2-repeat"),("A2-stratified","A2-stratrepeat")):
        assert streams[left][:768]==streams[right][:768]
        assert checkpoints[left][96]==checkpoints[right][96]
    for name in ("A2-repeat","A2-stratrepeat"):
        for i,x in enumerate(streams[name]):
            assert x==dict(streams[name][i%768],epoch=i//768)
    fields=("view_id","supports","qids")
    for name in ("random","stratified","wide","global","div","wide16","full"):
        for j in range(0,3072,4):
            key=lambda x:x["view_id"]
            a=sorted(streams["A2-original"][j:j+4],key=key)
            b=sorted(streams["A2-"+name][j:j+4],key=key)
            assert all(x[k]==y[k] for x,y in zip(a,b,strict=True) for k in fields)
        if name not in ("random","stratified"):
            assert all(x[k]==y[k] for x,y in zip(streams["A2-stratified"],streams["A2-"+name],strict=True)
                       for k in fields)
    return output


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    rows=summary(["A1-m512",*("A2-"+n for n in NAMES)])
    with args.out.open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows),digest(args.out))
