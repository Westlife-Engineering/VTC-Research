"""Validate the A path regression or the sole CB01 quality pass without scoring it."""
from __future__ import annotations
from pathlib import Path
import math

from confirmation_gate import verified_rows
from control import E,R,digest,get,sha
from runio import grouped,rows,product
from timing_schedule import edge,SIZES
from timing_verify import match
import timing_path_more as direct
import timing_path_overlap as combined
from overlap_verify import ARMS as R94, TIMING
from verify_run import state_for,readlines

ONLY={"hit","defect","coverage"}
LEVELS={"smoke":["smoke"],"regression":["regression"],"complete":["B"]}


def validate(c):
    level=c["level"]
    assert c["stage"]=="confirmation" and c["round"]=="CB01" and c["samples"]==LEVELS[level]
    assert c["audit"] is False and c["k"]==192 and c["cache"]=="pinned_host"
    assert c["max_workers"]==(6 if level=="smoke" else 8)
    assert not any(c.get(k) for k in ("cache_run","write_cache","reuse_index"))
    tag=c["development"]
    assert tag in ("TA03","TA05")
    root,f,st=state_for(tag)
    assert st["status"]=="verified" and st["receipt"]==sha(root/"review.json")
    a=f["config"]
    for k in ("tf32","size","model","backend","readout","dtype","cache","k","seed"):
        assert c[k]==a[k]
    assert c["extensions"]=={k:v for k,v in a["extensions"].items() if k in c["arms"]}
    assert c["comparison"]=={k:a["quality"][k] for k in c["arms"]}
    assert set(c["comparison"].values())<=set(c["requires"]) and tag in c["requires"]
    assert set(a["assets"])<=set(c["assets"])
    prior=c["previous"]
    assert (prior is None)==(level=="smoke")
    if prior:
        _,p,status=state_for(prior)
        assert status["status"]=="verified" and prior in c["requires"]
        assert p["config"]["confirmation"]==c["confirmation"] and p["config"]["arms"]==c["arms"]
        assert p["config"]["level"]==("smoke" if level=="regression" else "regression")
        assert all(sha(E/n)==v for n,v in p["code"].items())
        assert all(sha(path)==v for path,v in p["assets"].items())
    if level=="complete":
        from confirmation_gate import check
        check(c)


def evidence(arm,sel,s):
    if arm.startswith("resize"):
        return dict(hit=None,defect=None,coverage=None)
    from worker import mask_evidence
    return mask_evidence(s,sel)


def verify_request(r,arm,s,metadata):
    assert r["arm"]==arm and all(r[k]==s[k] for k in ("id","sha256","role"))
    assert r["role"] in ("A","B") and all(math.isfinite(r[k]) for k in ("yes","no","score"))
    assert r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0
    side=edge(arm)//28
    assert r["n"]==side*side and r["grid"]==[side,side] and r["text_rows"]==37
    sel=r["selected"]
    assert sel==sorted(set(sel)) and all(type(i) is int and 0<=i<r["n"] for i in sel)
    assert len(sel)==(0 if arm in SIZES else 192) and r["k"]==(len(sel) or r["n"])
    if arm in SIZES:
        assert r["position_hash"]==r["position_hash_full"] and r["bank_bytes"]==0
    assert not any(r.get(k) for k in ("readout_arm","route_reused","search_reused"))
    assert 0<=r["bank_bytes"]<=metadata["tensor_bytes"]<=metadata["resident_bytes"]
    assert bool(r["bank_bytes"])==bool(metadata["tensor_bytes"])
    assert all(r[k]==v for k,v in evidence(arm,sel,s).items())
    out={k:v for k,v in r.items() if k not in ONLY}
    assert not set(out)&TIMING
    combined.check_request(out,metadata,product=product(s),split=s["role"])
    if arm not in R94:
        direct.match_path(out,out,repeat=True)
    return out


def match_timing(timed,r):
    """Check every returned online field. Only measurement and post-hoc coverage are excluded."""
    assert timed["role"]==r["role"]=="B" and timed["pass_id"]==0
    assert set(timed)>=TIMING and set(r)>=ONLY and not TIMING&set(r) and not ONLY&set(timed)
    assert {k:v for k,v in timed.items() if k not in TIMING}=={k:v for k,v in r.items() if k not in ONLY}


def check(root,f):
    from study import select_paths
    cfg=f["config"]
    validate(cfg)
    b=cfg["level"]=="complete"
    data=verified_rows("B",cfg) if b else rows(cfg["samples"])
    samples={s["id"]:s for s in data}
    arms=cfg["arms"]
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    sources=cfg["comparison"]
    refs,prev={},{}
    if not b:
        for name in sorted(set(sources.values())):
            for path in select_paths([name]):
                for r in readlines(path):
                    key=r["id"],r["arm"]
                    if key[0] in samples and sources.get(key[1])==name:
                        assert key not in refs and r["role"]=="A"
                        refs[key]=r
        assert len(refs)==len(arms)*len(data)
        if cfg["previous"]:
            for path in select_paths([cfg["previous"]]):
                for r in readlines(path):
                    key=r["id"],r["arm"]
                    assert key not in prev
                    prev[key]=r
    products={}
    matches=n=repeat=0
    for j,path in enumerate(files):
        subset=sorted(data[j::len(files)],key=product)
        done=get(path.parent/"done.json")
        libs=path.parent/"libraries.jsonl"
        assert set(done["files"])=={str(path),str(libs)}
        assert done["level"]==cfg["level"] and done["arms"]==arms and done["images"]==len(subset)
        assert done["rows"]==done["primary_forwards"]==len(arms)*len(subset)
        assert done["id_hash"]==digest([r["id"] for r in subset])
        order=[]
        for obj in readlines(libs):
            key=obj["product"]
            order.append(key)
            assert products.setdefault(key,obj)==obj and set(obj["library"])==set(arms)
            for arm,t in obj["library"].items():
                assert set(t)=={key} and obj["resident_bytes"][arm]==t[key]["resident_bytes"]
                combined.check_library(arm,key,t[key])
        assert order==list(grouped(subset))
        stream=readlines(path)
        for s in subset:
            sid=s["id"]
            inputs={}
            bykey={}
            for a in arms:
                r=next(stream)
                key=sid,a
                base=verify_request(r,a,s,products[product(s)]["library"][a][product(s)])
                sig=[r[x] for x in ("visual_hash","position_hash_full","ids_hash","mask_hash")]
                assert inputs.setdefault(edge(a),sig)==sig
                bykey[key]=base
                if not b:
                    ref=refs.pop(key)
                    match(base,ref)
                    combined.match_path(base,ref)
                    assert all(r[k]==ref[k] for k in ONLY)
                    matches+=1
                if key in prev:
                    assert prev.pop(key)==r
                    repeat+=1
                n+=1
            if set(R94)&set(arms):
                combined.check_same(bykey,arms)
        assert next(stream,None) is None
    assert not refs and not prev and n==len(arms)*len(samples)
    assert repeat==(6*len(arms) if cfg["level"]=="regression" else 0)
    assert len(products)==len(grouped(data)) and (not b or len(products)==27)
    return dict(images=len(samples),predictions=n,primary_forwards=n,repeated=repeat,
                A_quality_matches=matches,level=cfg["level"],libraries=digest(products))
