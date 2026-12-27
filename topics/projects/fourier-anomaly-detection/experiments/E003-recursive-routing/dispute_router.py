"""R28 quality implementation. Only the post-run auditor uses previously computed witnesses."""
from __future__ import annotations
from collections import Counter,defaultdict
import numpy as np
from arm_checks import EVIDENCE,same,eq_or_fail
from control import get,put,sha
from disputed import ARMS,PARENT,STATIC,pool,pick as matched,describe
from frontend import FULL_GRID
from route_arms import row_signature,greedy
from runio import sha_tensor,rows
from study import path_for,select_paths
from verify_run import readlines
import live_cuts as live
import joint

CHECKS=["r28_s","r28_j"]


def needs(a):
    assert a in ARMS+CHECKS
    return live.needs(PARENT)


def shared(f,k):
    maps=f.maps
    fit,_=live._fit(f.bank,live.NO_MEAN)
    branch,action,signals=live.classify(PARENT,maps,fit,k)
    gram=f.gram
    common=dict(branch=branch,signals=signals,gate_arm=live.NO_MEAN,maps_sha=row_signature(maps),
                gram_sha=row_signature(gram))
    low=None;p=None
    if branch=="L":
        j,low=greedy(f,action,k)
        static=j
    else:
        assert action==live.JOINT
        j=joint.select(maps[0],gram,k,"joint")[0]
        p=pool(maps[0],j,sha_tensor(f.p.query))
        static=p["static"]
    common.update(j_sha=row_signature(j),s_sha=row_signature(static))
    return j,static,common,low,p


def pick(f,arm,k=192):
    assert f.p.shape==FULL_GRID and k==192
    if not hasattr(f,"_r28"):f._r28=shared(f,k)
    j,static,common,low,p=f._r28
    if low is not None:return j,dict(common,**low)
    if arm=="r28_s":return static,dict(common,action="A192",x=None,steps=0)
    if arm=="r28_j":return j,dict(common,action=live.JOINT,x=None,steps=k)
    new=matched(p,arm)
    return new,dict(common,action=arm,x=None,steps=k,dispute=describe(p,arm))


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==(CHECKS+ARMS if cfg["audit"] else ARMS)
    assert cfg["audit"]==bool(not cfg.get("cache_run"))
    path=path_for("D28p","out/witness.json")
    assert f["assets"][str(path)]==sha(path)
    witness=get(path)
    data={v["id"]:v for v in rows(cfg["samples"])}
    control={sid:{} for sid in data}
    for src in select_paths(["G18"]):
        for r in readlines(src):
            if r["id"] in data and r["arm"] in (STATIC,PARENT):
                control[r["id"]][r["arm"]]=r
    previous={}
    if cfg["repeat_parent"]:
        for src in select_paths([cfg["repeat_parent"]]):
            for v in readlines(src):
                if v["arm"] in cfg["arms"]:previous[v["id"],v["arm"]]=v
    repeated=len(previous);counts=defaultdict(Counter);checked=0
    for src in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        lines=iter(readlines(src))
        for first in lines:
            sid=first["id"];old=control.pop(sid);w=witness[sid]
            high=w["branch"]=="H"
            sample=data[sid];group={}
            totals=counts[sample["dataset"],sample["role"]]
            totals.update(images=1,high=int(high),low=int(not high))
            for i,a in enumerate(cfg["arms"]):
                r=first if i==0 else next(lines)
                assert (sid,a)==(r["id"],r["arm"])
                if (sid,a) in previous:
                    z=previous.pop((sid,a))
                    assert all(r[k]==z[k] for k in r.keys()|z.keys() if k!="readout_arm")
                assert all(v==r[k] for k,v in w.items() if k!="results")
                for known in (*old.values(),*group.values()):eq_or_fail(r,known)
                group[a]=r
                if not high or a in CHECKS:
                    parent=STATIC if a=="r28_s" else PARENT
                    same(r,old[parent],(*EVIDENCE,"steps","action","x","signals","branch","maps_sha"))
                    assert "dispute" not in r
                else:
                    truth=w["results"][a]
                    assert r["action"]==a and r["steps"]==192 and r["x"] is None
                    assert row_signature(np.asarray(r["order"],np.int64))==truth["order_sha"]
                    assert r["dispute"]=={k:v for k,v in truth.items() if k!="order_sha"}
                    for parent,key in ((STATIC,"changed_vs_s"),(PARENT,"changed_vs_j")):
                        assert len(set(r["selected"])-set(old[parent]["selected"]))==truth[key]
                    checked+=1
    assert not control and not previous
    dest=root/"arm_checks.json"
    put(dest,dict(summary=[dict(dataset=d,role=r,**v) for (d,r),v in sorted(counts.items())],
                  repeated=repeated,checks=checked))
    return dict(arm_rows=len(data)*len(cfg["arms"]),arm_checks=sha(dest),high_checks=checked,repeated=repeated)
