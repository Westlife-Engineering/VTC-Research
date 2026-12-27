"""Frozen direct-square resize control. Uses every row at its own resolution."""
from __future__ import annotations
import math
import torch
from frontend import Host, prepare, score, prompt_signature
from control import R,E,get,sha,append,digest,put
from runio import Shard,rows,rgb,sha_tensor,product
from timing_schedule import SIZES,edge
from verify_run import readlines,state_for


def spec(cfg):
    assert cfg["stage"]=="resize" and cfg["k"]==0 and not cfg.get("cache_run")
    assert not cfg["write_cache"] and cfg["size"]=={a:edge(a) for a in cfg["arms"]}
    assert set(cfg["arms"])<=set(SIZES)-{"Full"}
    root,_,state=state_for(cfg["scale_parent"])
    assert state["status"]=="verified" and sha(root/"review.json")==state["receipt"]
    assert sha(root/"summary.json")==get(root/"review.json")["details"]["time_summary"]
    scales=get(root/"summary.json")["scale"]
    assert cfg["scale_parent"] in cfg["requires"]
    assert cfg["scale_selection"]=={a:scales[a] for a in cfg["scale_targets"]}
    assert set(cfg["arms"])<={scales[a]["chosen"] for a in cfg["scale_targets"]}


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    spec(cfg)
    host=Host()
    data=rows(cfg["samples"])[ex.i::ex.n]
    arms=cfg["arms"]
    log=ex.w/"predictions.jsonl"
    for i,s in enumerate(data):
        with rgb(s) as image:
            for arm in arms:
                side=edge(arm)
                p=prepare(host,image,edge=side,check=cfg["audit"])
                assert p.shape==(side//28,)*2 and len(p.query)==(side//28)**2
                if cfg["audit"]:
                    assert host.options(p,["Yes","No"])==[9454,2753]
                diff,yes,no,pos=score(host,p,None,audit=cfg["audit"])
                entry=dict(id=s["id"],sha256=s["sha256"],role=s["role"],arm=arm,**prompt_signature(p),
                           action=arm,x=None,branch="single",steps=0,k=len(p.query),order=[],selected=[],
                           score=diff,yes=yes,no=no,position_hash=sha_tensor(pos),readout_arm=arm,
                           hit=None,defect=None,coverage=None)
                assert entry["position_hash"]==entry["position_hash_full"] and entry["text_rows"]==37
                append(log,entry)
                del p,pos
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=s["id"],peak=torch.cuda.max_memory_allocated())
    ex.finish([log],arms=arms,images=len(data),rows=len(data)*len(arms),
              id_hash=digest([s["id"] for s in data]),audit=cfg["audit"])


def check_resize(root,f):
    cfg=f["config"]; spec(cfg)
    assert all(sha(E/s)==v for s,v in f["code"].items())
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    data=rows(cfg["samples"]);arms=cfg["arms"]
    assert len(files)==len(get(root/"state.json")["workers"])
    seen=set();count=0
    previous={};matched=0
    if cfg.get("repeat_parent"):
        from study import select_paths
        for path in select_paths([cfg["repeat_parent"]]):
            for p in readlines(path):
                key=(p["id"],p["arm"])
                assert key not in previous
                previous[key]=p
    for i,file in enumerate(files):
        subset=data[i::len(files)]
        done=get(file.parent/"done.json")
        assert done["id_hash"]==digest([s["id"] for s in subset]) and done["images"]==len(subset)
        assert done["arms"]==arms and done["rows"]==len(subset)*len(arms)
        output=readlines(file)
        for s in subset:
            assert s["id"] not in seen
            seen.add(s["id"])
            for a in arms:
                p=next(output);side=edge(a)//28
                assert p["id"]==s["id"] and p["sha256"]==s["sha256"] and p["role"]==s["role"]
                assert p["arm"]==p["action"]==p["readout_arm"]==a
                assert p["yes"]-p["no"]==p["score"] and math.isfinite(p["score"])
                assert p["grid"]==[side,side] and p["k"]==p["n"]==side*side and p["text_rows"]==37
                assert p["position_hash"]==p["position_hash_full"] and p["selected"]==p["order"]==[]
                assert p["hit"] is p["defect"] is p["coverage"] is None
                if (s["id"],a) in previous:
                    assert p==previous.pop((s["id"],a))
                    matched+=1
                count+=1
        assert next(output,None) is None
    assert len(seen)==len(data) and not previous
    return dict(images=len(data),predictions=count,primary_forwards=count,repeated=matched,
                rows={a:(edge(a)//28)**2 for a in arms},scale_parent=cfg["scale_parent"])


if __name__=="__main__":
    main()
