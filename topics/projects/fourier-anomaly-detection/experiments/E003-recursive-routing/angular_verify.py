"""R115 validation. Match the original R01 query, winner, visible cells and position per image."""
from collections import Counter
import math
from pathlib import Path

from control import get, digest, sha, R
from carrier_verify import Reads, comparable, valid_hash
from runio import grouped, rows, product, sha_tensor
from mosaic_verify import LEVELS

LAYOUTS={"A":"A192","U":"uniform"}
MODES=["out","in","shift","double"]
ARMS=[f"a115_{layout}_{mode}" for layout in LAYOUTS for mode in MODES]


def validate(cfg):
    from launch import FROZEN
    assert cfg["round"]=="R115" and cfg["stage"]=="angular" and cfg["arms"]==ARMS
    assert cfg["modes"]==MODES and cfg["layouts"]==LAYOUTS
    assert cfg["k"]==192 and cfg["size"]==672 and not cfg["write_cache"]
    level=cfg["level"]
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert cfg["max_workers"]<=(6 if level=="smoke" else 8)
    parent=get(FROZEN/"R01.json")
    assert cfg["reference_run"]==parent["run_id"]
    assert all(cfg[k]==parent["config"][k] for k in ("model","tf32","backend","dtype","readout"))
    assert cfg["cache_run"]==(None if cfg["audit"] else cfg["reference_run"]) and not cfg.get("reuse_index")
    assert {"angular_worker.py","angular_verify.py","angular_rows.py","test_angular_rows.py",
            "test_angular_verify.py","stage_angular.py","worker.py","study.py","carrier_worker.py",
            "carrier_verify.py","partition_verify.py","directed_verify.py","route_arms.py"}<=set(cfg["code"])
    prev=cfg["repeat_parent"]
    assert (prev is None)==(level=="smoke")
    assert cfg["requires"]==["R01"]+([prev] if prev else [])
    if prev:
        c=get(FROZEN/(prev+".json"))["config"]
        assert c["level"]==("smoke" if level=="regression" else "regression")
        assert c["stage"]=="angular" and c["arms"]==ARMS


def provenance():
    from carrier_source import stream
    by={}
    for item in stream("R01",LAYOUTS.values()):
        pair=by.setdefault(item["id"],{})
        assert item["arm"] not in pair
        pair[item["arm"]]={k:item[k] for k in
                           ("id","sha256","role","score","yes","no","position_hash","selected")}
    assert len(by)==12221 and all(set(v)==set(LAYOUTS.values()) for v in by.values())
    return by


def image_inputs(sid,g,bank,rec):
    import numpy as np
    from safetensors import safe_open
    import torch
    from frontend import cache_path
    from partition_verify import load_prompt
    q,pos,qpos=load_prompt(sid,rec)
    with safe_open(cache_path(sid),framework="pt",device="cpu") as src:
        a,nn=src.get_tensor("a"),src.get_tensor("nn")
    assert a.shape==(576,) and nn.shape==(576,10) and nn.dtype==torch.long
    assert nn.min()>=0 and nn.max()<len(bank)
    first=nn[:,0].contiguous()
    assert g["nn_sha"]==sha_tensor(first) and g["distance_sha"]==sha_tensor(a)
    import angular_rows as op
    val=g["info"]
    op.check_info(val)
    if "audit" in g:
        proof=g["audit"]
        assert proof["rows"]==576 and proof["fallback"]==val["fallback"]
        assert proof["checked"]==576-val["fallback"] and set(proof["modes"])==set(MODES)
        for v in proof["modes"].values():
            assert 0<=v["relative_max"]<=op.VECTOR_TOL
            assert 0<=v["angle_error_max"]<=op.ANGLE_TOL
            assert 0<=v["norm_max"]<=op.NORM_TOL
            assert min(v["direction_checked"],v["unresolved"])>=0
            assert v["direction_checked"]+v["unresolved"]==proof["checked"]
    ref=bank.index_select(0,first)
    assert val["query_sha"]==sha_tensor(q) and val["reference_sha"]==sha_tensor(ref)
    assert sorted(set(val["fallback_rows"]))==val["fallback_rows"]
    assert len(val["fallback_rows"])==val["fallback"] and set(val["fallback_rows"])<=set(range(576))
    assert set(val["modes"])==set(MODES) and valid_hash(val["geometry_sha"])
    for z in val["modes"].values():
        assert valid_hash(z["sha256"]) and 0<=z["changed"]<=576-val["fallback"]
        for k in ("angle","norm"):
            v=z[k+"_max"]
            assert math.isfinite(v) and 0<=z[k+"_mean"]<=v+1.e-7
    ids=sorted(np.argsort(-a.numpy(),kind="stable")[:192].tolist())
    return q,pos,qpos,ids


def compare_rows(items,original,info,reading,q,rec,s,ids):
    from worker import mask_evidence
    assert [r["arm"] for r in items]==ARMS
    assert set(info["baseline"])==(set(LAYOUTS.values()) if reading.audit else set())
    for number,(layout,arm) in enumerate(LAYOUTS.items()):
        base=original[arm]
        selection=base["selected"]
        assert len(selection)==len(set(selection))==192 and sorted(selection)==selection
        if layout=="A":
            assert selection==ids
        if reading.audit:
            reading.check(info["baseline"][arm],selection,arm,q,base)
        for k,m in enumerate(MODES):
            r=items[number*len(MODES)+k]
            assert r["branch"]=="single" and r["layout"]==layout and r["mode"]==m
            assert r["selected"]==selection and r["position_hash"]==base["position_hash"] and r["k"]==192
            assert all(r[t]==base[t]==s[t] for t in ("id","sha256","role"))
            assert all(r[t]==v for t,v in rec["signature"].items())
            assert all(r[t]==v for t,v in mask_evidence(s,selection).items())
            assert r["transformed_sha"]==info["info"]["modes"][m]["sha256"]
            reading.check(r,selection,r["arm"],None)
    assert reading.calls==info["primary"]


def check(root,f):
    from study import select_paths
    from verify_run import readlines
    from worker import get_cache
    from safetensors import safe_open
    cfg=f["config"]
    validate(cfg)
    data=rows(cfg["samples"])
    orig=provenance()
    cache=get_cache(cfg["reference_run"])
    audit=cfg["audit"]
    prior={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            p=Path(path).parent/"rows.jsonl"
            assert sha(p)==get(p.parent/"done.json")["files"][str(p)]["sha256"]
            stream=readlines(path)
            for g in readlines(p):
                assert g["id"] not in prior
                prior[g["id"]]=g["info"],[next(stream) for _ in ARMS]
            assert next(stream,None) is None
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    images=checked=primary=fallback=repeated=0
    samples=Counter()
    for i,path in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        proof=path.parent/"rows.jsonl"
        done=get(path.parent/"done.json")
        assert set(done["files"])=={str(proof),str(path)} and done["arms"]==ARMS
        assert done["audit"]==audit and done["images"]==len(subset) and done["rows"]==len(subset)*len(ARMS)
        assert done["id_hash"]==digest([s["id"] for s in subset])
        stream,meta=readlines(path),readlines(proof)
        cells=set()
        calls=0
        for k,batch in grouped(subset).items():
            folder=R/"bank"/k
            cert=get(folder/"verified.json")
            with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as file:
                bank=file.get_tensor("merger")
                assert bank.shape==(len(cert["refs"])*576,3584)
                for s in batch:
                    sid=s["id"]
                    rec=cache[sid]
                    g=next(meta)
                    assert g["id"]==sid and g["cache_sha"]==rec["file"]
                    assert rec["image"]==s["sha256"] and g["bank"]==cert["files"]["bank.safetensors"]["sha"]
                    bucket=k,s["role"]
                    assert ("audit" in g)==(audit or bucket not in cells)
                    cells.add(bucket)
                    if "audit" in g:
                        assert isinstance(g["audit"],dict) and g["audit"]
                        checked+=1
                    q,pos,qpos,ids=image_inputs(sid,g,bank,rec)
                    reading=Reads(audit,pos,qpos)
                    items=[next(stream) for _ in ARMS]
                    compare_rows(items,orig.pop(sid),g,reading,q,rec,s,ids)
                    if sid in prior:
                        # Prechecks call every arm. Full evaluation can reuse a readout for
                        # an identical active tensor, after checking the reuse map above.
                        old_info,old_items=prior.pop(sid)
                        assert g["info"]==old_info and comparable(items)==comparable(old_items)
                        repeated+=len(ARMS)
                    calls+=reading.calls
                    fallback+=g["info"]["fallback"]
                    images+=1
                    samples[s["role"]]+=1
            del bank
        assert calls==done["primary_forwards"] and done["grids"]==len(cells)
        assert next(stream,None) is None and next(meta,None) is None
        primary+=calls
    assert not prior and images==len(data)
    assert repeated==dict(smoke=0,regression=6,complete=72)[cfg["level"]]*len(ARMS)
    return dict(images=images,predictions=len(ARMS)*images,primary_forwards=primary,repeated=repeated,
                by_role=dict(samples),rows=images*576,fallback=fallback,fp64_audit_images=checked)
