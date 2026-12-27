"""Verify donor crossing, receiver-only visualization, exact budget and R23 paired scores."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from safetensors import safe_open
from arm_checks import same,VISUAL,EVIDENCE,eq_or_fail
from control import R,sha,get,put
from frontend import cache_path
from paired import label
from runio import rows,product
from study import path_for,select_paths
from verify_run import readlines
from worker import get_cache
from swap_plan import PARENT,CONTROL,ARMS,BIN,ROTATE,SWAP,material
from swap_router import assignment,select,ALL
from tables import output


def predictions(tag):
    for file in select_paths([tag]):
        yield from readlines(file)


def controls(data):
    output={}
    for v in predictions("R19"):
        if v["arm"]==PARENT:
            assert v["id"] not in output and data[v["id"]]["sha256"]==v["sha256"]
            output[v["id"]]=v
    assert output.keys()==data.keys()
    return output


def original(sid,index):
    path=cache_path(sid)
    assert sha(path)==index[sid]["file"]
    with safe_open(path,framework="pt",device="cpu") as f:
        assert f.metadata()["id"]==sid
        return f.get_tensor("a").numpy()


def audit(root,f):
    cfg=f["config"]
    assert cfg["extension"]=="swap_router" and cfg["k"]==192 and cfg["offline_only"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS)
    assert cfg["assignment"] in cfg["assets"] and R/cfg["assignment"]==path_for("D23","out/assignment.json")
    data={v["id"]:v for v in rows(["A","calibration"])}
    request={r["id"] for r in rows(cfg["samples"])}
    assert request<=data.keys()
    parent=controls(data)
    table=assignment()
    assert table==material(data,select_paths(["R19"]))[0]
    index=get_cache(cfg["prompt_source"])
    if not cfg["audit"]:assert cfg["cache_run"]==cfg["prompt_source"]
    before={}
    if cfg["repeat_parent"]:
        for previous in predictions(cfg["repeat_parent"]):
            if previous["arm"] in cfg["arms"]:
                k=previous["id"],previous["arm"]
                assert k not in before
                before[k]=previous
    seen=set();events=defaultdict(Counter);repeat=0
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        source=iter(readlines(file))
        for first in source:
            sid=first["id"]
            assert sid not in seen and sid in request
            seen.add(sid)
            s=data[sid];prior=parent[sid];image=prior["visual_hash"];a=original(sid,index)
            assert prior["merger_sha"]==hashlib.sha256(a.tobytes()).hexdigest()
            donors=table[image]["donor"]
            bins=np.argsort(np.argsort(a,kind="stable"))//24
            for j,arm in enumerate(cfg["arms"]):
                r=next(source) if j else first
                assert r["arm"]==arm and r["id"]==sid and r["branch"]==prior["branch"]
                same(r,prior,VISUAL);eq_or_fail(r,prior)
                expected,meta=select(arm,image,table,a)
                assert all(r[k]==v for k,v in meta.items()) and expected.tolist()==r["order"]
                if cfg["audit"]:assert r["readout_arm"]==arm
                orig=prior["selected"];now=r["selected"]
                shared=len(set(orig).intersection(now))
                assert shared==r["shared"] and len(now)==192
                if arm==CONTROL:same(r,prior,EVIDENCE)
                if arm==ROTATE:assert now==[575-i for i in orig[::-1]]
                if arm==BIN:assert sorted(bins[now])==sorted(bins[orig])
                if arm==SWAP:assert table[donors]["order"]==r["order"]
                if (sid,arm) in before:
                    v=before.pop((sid,arm))
                    same(r,v,(*VISUAL,*EVIDENCE,*meta))
                    repeat+=1
                key=s["dataset"],s["product"],s["role"],label(s),r["branch"],arm
                events[key].update(images=1,shared=shared,sets_changed=int(now!=orig),reference=192,
                                  own_donor=int(arm==SWAP and donors==image))
    assert seen==request and not before
    evidence=root/"arm_checks.json"
    terms=("dataset","product","role","size","branch","arm")
    put(evidence,dict(totals=[dict(zip(terms,k),**dict(c)) for k,c in sorted(events.items())]))
    return dict(arm_checks=sha(evidence),repeated=repeat,arm_rows=len(seen)*len(cfg["arms"]))


def main(path):
    from swap_blocks import analyze
    cfg=get(path)["config"]
    assert cfg["parents"]==["S23","D23","R19","R23"] and cfg["pred"]==["R19","R23"]
    data={s["id"]:s for s in rows(["A","calibration"])}
    parent=controls(data)
    lookup={r["visual_hash"]:i for i,r in parent.items()}
    assert len(lookup)==len(parent)
    donors={};scores={PARENT:{i:r["score"] for i,r in parent.items()},SWAP:{}}
    for v in predictions("R23"):
        if v["arm"]!=SWAP:continue
        i=v["id"];j=lookup[v["source_visual"]]
        assert i not in donors and parent[i]["branch"]==v["branch"]==parent[j]["branch"]
        assert v["order"]==parent[j]["order"]
        donors[i]=j;scores[SWAP][i]=v["score"]
    result=analyze(data,donors,scores)
    base=get(path_for("S23","out/summary.json"))
    ref={r["dataset"]:r for r in base["pairs"] if r["candidate"]==SWAP and r["reference"]==PARENT}
    assert len(result["pairs"])==2
    for row in result["pairs"]:
        before=ref[row["dataset"]]
        for k in ("tiny_recall","recall","fpr"):
            assert abs(before[k]["point"]-row[k]["point"])<1.e-10
    folder=path.parent/"out";folder.mkdir()
    put(folder/"summary.json",result)
    output(folder,"blocks",({k:json.dumps(v,sort_keys=True,separators=(",",":"))
                              if isinstance(v,dict) else v for k,v in r.items()} for r in result["blocks"]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
