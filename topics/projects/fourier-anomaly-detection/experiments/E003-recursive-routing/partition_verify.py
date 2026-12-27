"""Independent reconstruction of R104 allocations, coordinates and image identities."""
from __future__ import annotations

import base64
from collections import Counter
from hashlib import sha256
import math
import re

import numpy as np

import partition_check as verify
from control import digest, get, sha
from runio import product, rows, sha_tensor


LEVELS = {"smoke":["smoke"], "regression":["regression"], "complete":["A","calibration"]}
MODES = ("dp","shift","uniform","gain","risk")
CASES = {f"m104_{m}_{op}":(m,op) for m in MODES for op in ("mean","medoid")}
CASES["m104_static_mean"] = "static","mean"
ARMS = list(CASES)
STATIC = np.arange(576,dtype=np.int64).reshape(24,24)[1::3].ravel()
STATIC_GROUP = np.column_stack((STATIC-24,STATIC,STATIC+24,np.full(192,-1,np.int64)))


def spec():
    return {a:dict(mode=m,how=op,uses_reference=m=="risk") for a,(m,op) in CASES.items()}


def validate(cfg):
    from launch import FROZEN
    level = cfg["level"]
    assert cfg["stage"]=="partition" and cfg["round"]=="R104" and cfg["arms"]==ARMS
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert cfg["model"]=="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dtype"]=="BF16" and cfg["backend"]=="sdpa" and cfg["tf32"] is False
    assert cfg["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753"
    assert cfg["layouts"]==spec() and cfg["size"]==672 and cfg["k"]==192
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert cfg["cache_run"]==(cfg["reference_run"] if level=="complete" else None)
    assert not any(cfg.get(k) for k in ("write_cache","reuse_index","extension"))
    assert cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert {"partition_core.py","partition_check.py","partition_verify.py","stage_partition.py","frontend.py",
            "test_partition_worker.py","test_partition_verify.py","study.py","worker.py"}<=set(cfg["code"])
    assert {"R00c","R01"}<=set(cfg["requires"]) and cfg["cpu_parents"]==["D101f"]
    tag = cfg["repeat_parent"]
    if level=="smoke":
        assert tag is None
    else:
        parent = get(FROZEN/(tag+".json"))["config"]
        assert tag in cfg["requires"] and parent["stage"]=="partition" and parent["arms"]==ARMS
        assert parent["level"]==("smoke" if level=="regression" else "regression")


def decode(s, shape):
    data = np.frombuffer(base64.b64decode(s,validate=True),dtype="<f4").reshape(shape)
    assert np.isfinite(data).all()
    return data


def recover(proof, risk):
    d = decode(proof["edges"],(144,6))
    assert d.min()>=0 and d.max()<4.0001
    a = decode(proof["risk"],(576,))
    assert a.tobytes()==risk.tobytes()
    plans = verify.plans(d,a)
    assert set(proof["solutions"])==set(plans)==set(MODES)
    for m,p in plans.items():
        raw = np.concatenate([x.ravel() for x in (p.counts,p.labels,p.anchors,p.members)]).astype("<i2")
        record = proof["solutions"][m]
        assert record["partition_sha"]==sha256(raw.tobytes()).hexdigest()
        assert record["loss"]==p.loss>=plans["dp"].loss>=0.
        assert np.array_equal(np.sort(p.members[p.members!=-1]),np.arange(576))
        assert np.all((p.members==p.anchors[:,None]).any(axis=1)) and (np.diff(p.anchors)>0).all()
    return plans,d


def source(f):
    from study import info, path_for
    root,meta,st,_ = info("D101f")
    assert f["cpu"]["D101f"]==dict(run_id=root.name,receipt=st["receipt"])
    audit = get(path_for("D101f","out/audit.json"))
    path = path_for("D101f","out/x.npy")
    assert sha(path)==audit["files"]["x.npy"] and meta["config"]["channels"][0]=="merger"
    ids = sorted(x["id"] for x in rows(["A","calibration"]))
    assert digest(ids)==audit["axes"]["query"]["ids"] and len(ids)==len(set(ids))==12221
    x = np.load(path,allow_pickle=False,mmap_mode="r")
    assert x.shape==(12221,4,576) and x.dtype==np.float32
    return dict(zip(ids,x[:,0,:],strict=True))


def coordinates(pos,qpos,anchors):
    assert pos.shape==(3,1,613) and qpos.shape==(576,)
    keep = np.ones(613,bool)
    keep[qpos]=False
    keep[qpos[anchors]]=True
    assert keep.sum()==229
    return sha256(pos[:,:,keep].tobytes(order="C")).hexdigest()


def load_prompt(sid, cache):
    from frontend import cache_path
    from safetensors import safe_open
    path = cache_path(sid)
    assert sha(path)==cache["file"]
    with safe_open(path,framework="pt",device="cpu") as f:
        assert f.metadata()["id"]==sid
        q,pos,qpos = [f.get_tensor(k) for k in ("query","pos","qpos")]
    assert sha_tensor(pos)==cache["signature"]["position_hash_full"]
    assert sha_tensor(q)==cache["signature"]["visual_hash"]
    return q,pos.numpy(),qpos.numpy()


def check_distances(q, d):
    # Use FP64 norms and a 24x24 image view, without the worker's block indices.
    x = q.float().numpy().astype(np.float64)
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    y = x.reshape(24,24,-1)
    v = [y[i::2,j::2,:].reshape(144,-1) for i in range(2) for j in range(2)]
    ref = np.column_stack([np.square(a-b).sum(axis=1) for i,a in enumerate(v) for b in v[i+1:]])
    err = float(np.max(np.abs(d-ref)))
    assert err<5e-6,err
    return err


def active_hash(q, anchors, members, how):
    import torch
    assert q.dtype==torch.bfloat16 and how in ("mean","medoid")
    if how=="medoid":
        return sha_tensor(q[anchors])
    # Reconstruct all terms independently on the CPU, with explicit zeros.
    x = q.float()
    values = []
    for column in members.T:
        v = x[np.maximum(0,column)]
        v[column<0]=0.
        values.append(v)
    w = torch.from_numpy((members!=-1).sum(axis=1)[:,None]).float()
    y = ((values[0]+values[1])+(values[2]+values[3]))/w
    return sha_tensor(y.to(torch.bfloat16))


def positions(rec,sample,arm,anchors,sig,phash):
    from worker import mask_evidence
    assert (rec["id"],rec["role"],rec["sha256"])==(sample["id"],sample["role"],sample["sha256"])
    assert rec["readout_arm"]==rec["arm"]==arm
    assert rec["k"]==192 and rec["selected"]==anchors.tolist()
    assert (rec["branch"],rec["how"])==CASES[arm]
    assert all(rec[k]==v for k,v in sig.items())
    assert rec["n"]==576 and rec["grid"]==[24,24] and rec["text_rows"]==37
    assert re.fullmatch("[a-f0-9]{64}",rec["active_sha"]) and rec["position_hash"]==phash
    assert rec["score"]==rec["yes"]-rec["no"] and math.isfinite(rec["score"])
    assert rec["yes"]<=0 and rec["no"]<=0
    assert all(rec[k]==v for k,v in mask_evidence(sample,rec["selected"]).items())


def reference(inputs, cfg):
    from study import select_paths
    from verify_run import readlines
    # Compare static centers directly with accepted uniform predictions.
    expected = {r["id"] for r in inputs}
    out = {}
    for path in select_paths(["R00c" if cfg["audit"] else "R01"]):
        for r in readlines(path):
            if r["arm"]=="uniform" and r["id"] in expected:
                assert r["id"] not in out and r["selected"]==STATIC.tolist()
                out[r["id"]] = r["position_hash"]
    assert set(out)==expected
    return out


def check(root, f):
    from worker import get_cache
    from study import select_paths
    from verify_run import readlines
    cfg = f["config"]
    validate(cfg)
    inputs = rows(cfg["samples"])
    cache = get_cache(cfg["reference_run"])
    risk = source(f)
    files = sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    parent = {}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for a in readlines(path):
                key = a["id"],a["arm"]
                assert key not in parent
                parent[key]=a
    static = reference(inputs,cfg)
    checked = matched = total = 0
    changed = Counter()
    seen = set()
    audited = set()
    same_inputs = 0
    pos = None
    worst = 0.
    for j,path in enumerate(files):
        subset = sorted(inputs[j::len(files)],key=product)
        rec = get(path.parent/"done.json")
        assert rec["images"]==len(subset) and rec["rows"]==rec["primary_forwards"]==len(subset)*len(ARMS)
        assert rec["arms"]==ARMS and rec["audit"]==cfg["audit"]
        assert rec["id_hash"]==digest([s["id"] for s in subset])
        raw = path.parent/"plans.jsonl"
        assert set(rec["files"])=={str(raw),str(path)}
        proof = readlines(raw)
        output = readlines(path)
        for s in subset:
            sid = s["id"]
            assert sid not in seen
            seen.add(sid)
            plan = next(proof)
            assert plan["id"]==sid and plan["cache_sha"]==cache[sid]["file"]
            assert cache[sid]["image"]==s["sha256"] and cache[sid]["id"]==sid
            sig = cache[sid]["signature"]
            groups,d = recover(plan,risk[sid])
            cell = j,product(s),s["role"]
            if cfg["audit"] or cell not in audited:
                q,pos,qpos = load_prompt(sid,cache[sid])
                audited.add(cell)
                pos_hash = sha256(pos.tobytes(order="C")).hexdigest()
                worst = max(worst,check_distances(q,d))
                checked+=1
            else:
                q = None
            assert pos_hash==sig["position_hash_full"]
            ph = {}
            previous = {}
            readings = {}
            for arm,(mode,how) in CASES.items():
                a = next(output)
                if mode=="static":
                    anchors,members = STATIC,STATIC_GROUP
                else:
                    anchors,members = groups[mode].anchors,groups[mode].members
                if mode not in ph:
                    ph[mode] = coordinates(pos,qpos,anchors)
                positions(a,s,arm,anchors,sig,ph[mode])
                if mode=="static":
                    assert ph[mode]==static.pop(sid)
                if q is not None:
                    assert a["active_sha"]==active_hash(q,anchors,members,how), (mode,how)
                if (sid,arm) in parent:
                    assert parent.pop((sid,arm))==a
                    matched+=1
                key = a["position_hash"],a["active_sha"]
                score = a["yes"],a["no"]
                same_inputs += int(key in readings)
                assert readings.setdefault(key,score)==score
                if mode in previous:
                    b = previous[mode]
                    assert b["selected"]==a["selected"] and b["position_hash"]==a["position_hash"]
                    changed[mode]+=int(b["active_sha"]!=a["active_sha"])
                    if b["active_sha"]==a["active_sha"]:
                        assert (b["yes"],b["no"])==(a["yes"],a["no"])
                previous[mode]=a
                total+=1
        assert next(proof,None) is None and next(output,None) is None
    assert len(seen)==len(inputs) and not parent and not static
    assert matched=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]*len(ARMS)
    assert set(changed)==set(MODES) and min(changed.values())>0
    assert checked==(len(inputs) if cfg["audit"] else len(audited))
    return dict(images=len(seen),predictions=total,repeated=matched,primary_forwards=total,
                cpu_checked=checked,cpu_strata=len(audited),same_inputs=same_inputs,
                independent_plans=5*len(seen),risk_matches=len(seen),
                max_abs_d2_error=worst,changed=dict(changed),static_centers=len(seen),
                lm_visual_rows=192,original_patch_rows=2304)
