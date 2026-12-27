"""R83. Bind both reference trajectories and audit single-winner consequences at all 192 steps."""
from collections import Counter,defaultdict
from itertools import combinations
import math

import numpy as np

from arm_checks import VISUAL,EVIDENCE,same,eq_or_fail
from control import get,sha,put
from direction_verify import COMMON
from divergence_router import ARMS,ALL,IDENTITY,MODES,INPUTS,PARENT,REFERENCES,CORNERS,CHECK
from online_equivalence import witnesses
from paired import label
from route_arms import row_signature
from runio import rows
from study import path_for,select_paths
from verify_run import readlines

K=192
BASES={"R19":[PARENT],"R74":[REFERENCES["vote"]],"R79":[REFERENCES["mixed8"]]}


def signature(row):
    return row_signature(np.asarray(row["order"],np.int64))


def first_difference(x,y):
    return next((t for t,(a,b) in enumerate(zip(x,y,strict=True),1) if a!=b),0)


def consequences(x,y,z,d,mode,prefix,first):
    """x is the natural continuation rule. y contributes just one forced decision at t."""
    order=x["order"]
    other=y["order"]
    changed=z["order"]
    assert len(order)==len(other)==len(changed)==K
    assert z["selected"]==sorted(set(changed)) and len(z["selected"])==K
    rank,gap=(d[prefix+"_"+k] for k in ("rank","gap"))
    assert math.isfinite(gap) and type(rank) is int
    if first:
        assert changed[:first]==other[:first] and first_difference(order,changed)==first
        assert 2<=rank<=577-first and gap>=0
        if gap==0:assert order[first-1]<changed[first-1]
    else:
        assert gap==rank==0 and changed==order==other
    arrived=np.full(576,193,dtype=np.int64)
    arrived[order]=np.arange(1,K+1)
    one=np.arange(1,K+1)
    shared=np.maximum(one,arrived[changed])
    delta=one-np.bincount(shared,minlength=194)[1:193].cumsum()
    assert (delta>=0).all()
    rejoin=0
    if first:
        assert delta[first-1]==1
        match=np.flatnonzero(delta[first:]==0)
        if len(match):
            rejoin=first+int(match[0])+1
            assert order[rejoin:]==changed[rejoin:] and not delta[rejoin-1:].any()
    assert d[prefix+"_rejoin"]==rejoin and d[prefix+"_max_diff"]==delta.max()
    u,v,w=[set(r["selected"]) for r in (x,y,z)]
    last=len(u-w)
    assert d[prefix+"_final_diff"]==last==delta[-1]
    assert (last==0)==(bool(rejoin) or not first)
    if last==0:same(x,z,("hit","coverage","score","yes","no","position_hash"))
    a="full" if prefix=="alt_once" else "alt"
    changes,outside=d[a+"_changes"],d[a+"_outside"]
    assert 0<=outside<=changes<=(K+1-first if first else 0) and bool(changes)==bool(first)
    assert not first or outside>=int(other[first-1] not in u)
    drop1=u-w
    drop2=u-v
    return dict(mode=mode,corner=prefix,images=1,diverged=int(first>0),first=first,opportunities=K-first+1 if first else 0,
                gap=gap,rank=rank,tied=int(first>0 and gap==0),second=int(rank==2),rejoined=int(rejoin>0),
                delay=rejoin-first if rejoin else 0,immediate=int(first>0 and rejoin==first+1),
                same_final=int(not last),peak=int(delta.max()),single=last,continuous=len(drop2),
                common_lost=len(drop1&drop2),extra_lost=len(drop1-drop2),further_lost=len(drop2-drop1),
                still_changed=int(last>0),unchanged_continuous=int(not drop2),
                alone_more=int(last>len(drop2)),combined_common=len(u&v&w),changes=changes,outside=outside,
                score_delta=z["score"]-x["score"],score_abs=abs(z["score"]-x["score"]),
                continuous_abs=abs(y["score"]-x["score"]),same_score=int(z["score"]==x["score"]))


def check(group,basis):
    assert list(group) in (ALL,ARMS)
    f=basis[PARENT]
    assert f["branch"] in ("L","H")
    low=f["branch"]=="L"
    for arm,row in group.items():
        assert row["arm"]==arm and row["original_sha"]==signature(f)
        same(row,f,COMMON)
        assert ("intervention" in row)==(low and arm!=CHECK)
        if arm==CHECK or not low:same(row,f,EVIDENCE)
        if arm in IDENTITY:same(row,basis[REFERENCES[IDENTITY[arm]]],EVIDENCE)
    for a,b in combinations((*group.values(),*basis.values()),2):eq_or_fail(a,b)
    for ref in REFERENCES.values():
        same(f,basis[ref],(*VISUAL,*COMMON))
        if not low:same(f,basis[ref],EVIDENCE)
    if not low:return []
    code=basis[REFERENCES["mixed8"]]
    out=[]
    for mode in MODES:
        s=basis[REFERENCES[mode]]
        sf,fs=(group[f"r83_{mode}_{c}"] for c in CORNERS)
        d=sf["intervention"]
        assert d==fs["intervention"] and d["mode"]==mode
        if CHECK in group:assert d==group["r83_"+mode]["intervention"]
        assert d["other_sha"]==signature(s)
        assert d["full_nn"]==s["full_nn"]==code["full_nn"]
        assert d["full_residual_sha"]==code["full_residual_sha"]
        assert d["residual_sha"]==s["residual_sha"]
        if mode=="vote":
            assert d["positions_sha"]==s["positions_sha"] and d["subset_sha"]==s["subset_sha"]
            assert d["search"]==s["short_nn"]
        else:
            assert d["packed_sha"]==s["packed_sha"] and d["decoded_sha"]==s["decoded_sha"]
            assert d["search"]==s["nn_sha"]
        first=first_difference(f["order"],s["order"])
        assert d["first"]==first
        assert d["full_winner"]==(f["order"][first-1] if first else -1)
        assert d["alt_winner"]==(s["order"][first-1] if first else -1)
        for x,y,row,corner in ((f,s,sf,CORNERS[0]),(s,f,fs,CORNERS[1])):
            out.append(consequences(x,y,row,d,mode,corner,first))
    return out


def audit(root,frozen):
    cfg=frozen["config"]
    assert cfg["extension"]=="divergence_router" and cfg["k"]==K and not cfg["write_cache"]
    assert cfg["arms"]==(ALL if cfg["audit"] else ARMS) and set(BASES)|{"R01"}<=set(cfg["requires"])
    data={r["id"]:r for r in rows(cfg["samples"])}
    n=len(data)
    assert n=={"smoke":6,"regression":72,"A":12221}[cfg["samples"][0]]
    assert cfg["audit"]==(n!=12221)==(not cfg["cache_run"])==(not cfg.get("reuse_index"))
    if n==12221:assert cfg["reuse_index"]["tag"]=="D01x" and "D01x" in frozen["cpu"]
    for tag in INPUTS:
        p=path_for(tag,"out/orders.json")
        assert frozen["cpu"][tag]["run_id"]==p.parent.parent.name and frozen["assets"][str(p)]==sha(p)
    controls=witnesses(frozen,data,BASES)
    earlier={}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for p in select_paths([cfg["repeat_parent"]]):
            for r in readlines(p):
                key=r["id"],r["arm"]
                if r["arm"] in cfg["arms"]:
                    assert key not in earlier and key[0] in data
                    earlier[key]=r
    repeated=len(earlier)
    assert repeated==len(cfg["arms"])*{6:0,72:6,12221:72}[n]
    grouped=defaultdict(Counter)
    hist=defaultdict(Counter)
    low=0
    for p in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(p))
        for first in stream:
            sid=first["id"]
            item=data[sid]
            group={}
            for i,arm in enumerate(cfg["arms"]):
                r=first if not i else next(stream)
                assert (r["id"],r["arm"],r["sha256"])==(sid,arm,item["sha256"])
                assert r["role"]==item["role"] and (not cfg["audit"] or r["readout_arm"]==arm)
                group[arm]=r
                if (sid,arm) in earlier:
                    prev=earlier.pop((sid,arm))
                    same(r,prev,(r.keys()|prev.keys())-{"readout_arm"})
            values=check(group,controls.pop(sid))
            if not values:continue
            assert len(values)==4
            low+=1
            ds,prod,role=item["dataset"],item["product"],item["role"]
            size=label(item) if role=="A" else "calibration"
            for x in values:
                mode,corner=x.pop("mode"),x.pop("corner")
                grouped[ds,prod,role,size,mode,corner].update(x)
                for k in ("first","single","continuous","peak","delay","outside","changes"):
                    if k=="delay" and not x["rejoined"]:continue
                    hist[ds,role,mode,corner,k][x[k]]+=1
                if x["diverged"]:
                    hist[ds,role,mode,corner,"rank"][x["rank"]]+=1
                for name in (("early" if x["first"]<=96 else "late") if x["diverged"] else "identical",
                             "second" if x["second"] else "nonsecond"):
                    hist[ds,role,mode,corner,name].update(x)
    assert not controls and not earlier
    assert sum(c["images"] for c in grouped.values())==len(ARMS)*low
    if n==12221:assert low==9299
    cols=("dataset","product","role","size","mode","corner")
    hcols=("dataset","role","mode","corner","kind")
    path=root/"arm_checks.json"
    put(path,dict(images=n,low=low,repeated=repeated,
        strata=[dict(zip(cols,k,strict=True),**v) for k,v in sorted(grouped.items())],
        distribution=[dict(zip(hcols,k,strict=True),values=dict(v)) for k,v in sorted(hist.items())]))
    return dict(arm_rows=n*len(cfg["arms"]),repeated=repeated,arm_checks=sha(path),low=low,unmodified=n-low,
                interventions=low*4,identities=3*n if cfg["audit"] else 0,independent=low*2 if cfg["audit"] else 0)
