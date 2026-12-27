"""R108 CPU verification. Reconstruct geometry and compare both pinned R97 endpoints."""
from __future__ import annotations
from collections import Counter
from itertools import product
import math

from control import get,digest
from runio import rows
from mosaic_verify import GLOBAL,HASHES,KEYS,LEVELS,hash_ok,id_hash


def name(w,r,l):
    return "m108_"+str(w)+str(r)+str(l)


def spec():
    return {name(w,r,l):[w,r,l] for w,r,l in product((0,1),repeat=3)}


DESIGN=spec()
ARMS=list(DESIGN)
REF={"m97_336":ARMS[0],"m97_coarse":ARMS[7]}
MATCH=(*KEYS,"active_sha")


def validate(cfg):
    layer=cfg["level"]
    assert cfg["stage"]=="geometry" and cfg["round"]=="R108" and cfg["arms"]==ARMS
    assert cfg["samples"]==LEVELS[layer] and cfg["audit"]==(layer!="complete")
    assert cfg["model"]=="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dtype"]=="BF16" and cfg["backend"]=="sdpa" and cfg["tf32"] is False
    assert cfg["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753"
    assert cfg["size"]==[336,672] and cfg["k"]==0 and cfg["axes"]==DESIGN
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index","extension"))
    assert cfg["max_workers"]<=(6 if layer=="smoke" else 8)
    assert {"geometry_tower.py","geometry_verify.py","test_geometry_verify.py","test_geometry_tower.py",
            "stage_geometry.py","mosaic_tower.py","mosaic_worker.py","mosaic_verify.py",
            "frontend.py","study.py"}<=set(cfg["code"])
    prev=cfg["repeat_parent"]
    assert cfg["requires"]==["R97"]+([prev] if prev else [])
    assert (prev is None)==(layer=="smoke")
    if prev:
        from launch import FROZEN
        z=get(FROZEN/(prev+".json"))["config"]
        assert z["stage"]=="geometry" and z["arms"]==ARMS and z["axes"]==DESIGN
        assert z["level"]==("smoke" if layer=="regression" else "regression")


def physical(w,r):
    step=2 if w else 4
    window=[(i+y)*12+j+x for i in range(0,12,step) for j in range(0,12,step)
            for y in range(step) for x in range(step)]
    rot=[(24*i+j)*(1+r) for i in range(12) for j in range(12)]
    return dict(w=w,r=r,window_lengths=[step*step*4]*((12//step)**2),
                patch_rows=576,merger_rows=144,block_rows=[576]*32,global_blocks=GLOBAL,
                window_sha=id_hash(window),rotary_ids_sha=id_hash(rot))


PHYS={(w,r):physical(w,r) for w,r in product((0,1),repeat=2)}


def row(rec,s,arm):
    w,r,l=DESIGN[arm]
    assert all(rec[key]==s[key] for key in ("id","role","sha256"))
    assert rec["arm"]==rec["action"]==rec["readout_arm"]==arm
    assert rec["branch"]=="single" and rec["order"]==rec["selected"]==[]
    assert rec["hit"] is rec["defect"] is rec["coverage"] is rec["x"] is None
    assert rec["refs"]==rec["steps"]==0 and rec["calls"]==1
    assert rec["yes"]-rec["no"]==rec["score"] and math.isfinite(rec["score"])
    assert max(rec["yes"],rec["no"])<=0
    assert all(hash_ok(rec[k]) for k in (*KEYS[3:8],"active_sha"))
    side=12*(1+l)
    assert rec["l"]==l and rec["grid"]==[side,side] and rec["n"]==side**2
    assert rec["text_rows"]==37 and rec["k"]==144 and rec["lm_rows"]==181
    assert (rec["position_hash"]==rec["position_hash_full"])==(l==0)
    if l==0:
        assert rec["active_sha"]==rec["visual_hash"]
    t=rec["tower"]
    assert hash_ok(t["pixels_sha"])
    assert t==dict(**PHYS[w,r],pixels_sha=t["pixels_sha"],active_sha=rec["active_sha"])


def shard_files(done,path,audit):
    # verify_run checks the bytes of registered files. Also require the full set.
    assert type(audit) is bool and done["audit"] is audit
    expected={str(path)}
    if audit:
        expected.add(str(path.with_name("controls.jsonl")))
    assert isinstance(done["files"],dict) and set(done["files"])==expected


def cross(batch,audit=None,*,required=False):
    assert not required or isinstance(audit,dict)
    assert list(batch)==ARMS
    by_l,by_wr,known={},{},{}
    for arm,v in batch.items():
        w,r,l=DESIGN[arm]
        t=v["tower"]
        pos=tuple(v[k] for k in ("ids_hash","mask_hash","position_hash","position_hash_full"))
        assert by_l.setdefault(l,pos)==pos
        assert by_wr.setdefault((w,r),t)==t
        value=(v["yes"],v["no"])
        assert known.setdefault((v["active_sha"],v["position_hash"]),value)==value
    assert by_l[0][2]!=by_l[1][2] and len(by_wr)==4
    assert len({v["pixels_sha"] for v in by_wr.values()})==1
    if audit is not None:
        assert isinstance(audit,dict) and set(audit)=={"00","01","10","11"}
        for (w,r),t in by_wr.items():
            item=audit[f"{w}{r}"]
            assert item["physical"]==[576]*34+[144]
            h=item["hashes"]
            assert set(h)==set(HASHES) and all(hash_ok(q) for q in h.values())
            assert all(h[q]==t[q] for q in ("active_sha","pixels_sha"))
        for k in ("packed_sha","pixels_sha","embed_sha"):
            assert len({v["hashes"][k] for v in audit.values()})==1
        assert len({v["hashes"]["rotary_sha"] for v in audit.values()})==4
        for w in (0,1):
            assert audit[f"{w}0"]["hashes"]["window_embed_sha"]==audit[f"{w}1"]["hashes"]["window_embed_sha"]
    return len({t["active_sha"] for t in by_wr.values()})


def check(root,f):
    from verify_run import readlines
    from study import select_paths
    cfg=f["config"]
    validate(cfg)
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    source=rows(cfg["samples"])
    ids={s["id"] for s in source}
    ref={}
    for path in select_paths(["R97"]):
        for row0 in readlines(path):
            if row0["id"] in ids and row0["arm"] in REF:
                key=row0["id"],REF[row0["arm"]]
                assert key not in ref
                ref[key]=tuple(row0[k] for k in ("sha256","role",*MATCH))
    n=len(ids)
    assert len(ref)==2*n
    parent={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for item in readlines(path):
                key=item["id"],item["arm"]
                assert key not in parent
                parent[key]=item
    assert len(parent)=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]*8
    repeated=len(parent)
    histogram=Counter()
    audit_count=0
    for i,path in enumerate(files):
        subset=source[i::len(files)]
        done=get(path.parent/"done.json")
        shard_files(done,path,cfg["audit"])
        assert done["rows"]==8*len(subset) and done["images"]==len(subset)
        assert done["towers"]==4*len(subset) and done["extra_towers"]==2*len(subset)*int(cfg["audit"])
        assert done["arms"]==ARMS and done["id_hash"]==digest([s["id"] for s in subset])
        output=readlines(path)
        if cfg["audit"]:
            controls=readlines(path.parent/"controls.jsonl")
        for sample in subset:
            sid=sample["id"]
            ids.remove(sid)
            batch={}
            for a in ARMS:
                rec=next(output)
                row(rec,sample,a)
                key=sid,a
                if a in REF.values():
                    assert tuple(rec[k] for k in ("sha256","role",*MATCH))==ref.pop(key),key
                if key in parent:
                    assert rec==parent.pop(key),key
                batch[a]=rec
            witness=None
            if cfg["audit"]:
                v=next(controls)
                assert v["id"]==sid
                witness=v["checks"]
            histogram[cross(batch,witness,required=cfg["audit"])]+=1
            audit_count+=int(cfg["audit"])
        assert next(output,None) is None
        if cfg["audit"]:
            assert next(controls,None) is None
    assert not ids and not parent and not ref and sum(histogram.values())==n
    return dict(images=n,predictions=n*8,primary_forwards=n*8,towers=n*4,extra_towers=2*audit_count,
                repeated=repeated,r97_endpoints=2*n,audited=audit_count,distinct_visuals=dict(histogram),
                patch_rows=576,lm_visual_rows=144)
