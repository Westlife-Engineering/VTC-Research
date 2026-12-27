"""R139. Check each arm, prefix order, retained prompt and the three parent readings."""
import math
from pathlib import Path
import re

from control import R, get, sha, digest
from directed_verify import original, location
import depth_plan as p
from runio import rows, product

KEYS=("position_hash_full","ids_hash","mask_hash")
VALUES=("score","yes","no","position_hash","initial_hash","exit_text_sha","input_sha")


def schedules():
    """Independently expand all 28 input lengths and the projection width."""
    z={}
    for l in ("R","A","F"):
        for d in (7,14,21):
            k=576 if l=="F" else 192
            for stop in ([True] if l=="F" else [True,False]):
                counts=([k]*d+[0]*(28-d)) if stop else [d*192//28]*28
                name="z139_"+l+("_stop" if stop else "_thin")+str(d)
                z[name]=dict(visual=counts[0],cut=sum(v>0 for v in counts),projected=counts[-1]+37,
                             visual_layer_rows=sum(counts),lm_layer_rows=sum(37+i for i in counts),
                             lm_dense_pairs=sum((37+i)**2 for i in counts))
    assert len(z)==15 and set(z)==set(p.ARMS)
    return z


def validate(cfg):
    from launch import FROZEN
    from stage_depth import CODE
    from study import path_for
    prev=cfg["repeat_parent"]
    level=cfg["level"]
    assert cfg["stage"]==p.STAGE and cfg["round"]=="R139" and cfg["decision"]==p.DOC
    assert cfg["arms"]==p.ARMS and cfg["layouts"]==p.LAYOUTS and cfg["schedule"]==schedules()
    assert cfg["samples"]==p.LEVELS[level] and cfg["audit"]==(level!="complete")
    assert (level=="smoke")== (prev is None)
    assert cfg["requires"]==p.PARENTS+([prev] if prev else [])
    ref=get(FROZEN/"R01.json")
    assert all(ref["config"][k]==cfg[k] for k in ("size","model","readout","dtype","tf32","backend"))
    assert cfg["k"]==0 and cfg["size"]==672 and cfg["reference_run"]==ref["run_id"]
    assert cfg["cache_run"]==(ref["run_id"] if level=="complete" else None)
    assert not any(cfg.get(q) for q in ("extension","reuse_index","write_cache"))
    assert 1<=cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert set(CODE)<=set(cfg["code"])
    index,=cfg["cpu_parents"]
    path=path_for(index,"out/choices.jsonl")
    assert cfg["ranks"]==str(path.relative_to(R)) and cfg["ranks"] in cfg["assets"]
    assert get(path_for(index,"out/summary.json"))["choices_sha256"]==sha(path)
    if prev:
        old=get(FROZEN/(prev+".json"))
        from control import E
        assert old["decision_hash"]==sha(E/cfg["decision"])
        for name in [*CODE,"frontend.py","runio.py"]:
            assert old["code"][name]==sha(E/name),name
        prev_cfg=old["config"]
        assert prev_cfg["level"]==dict(regression="smoke",complete="regression")[level]
        for k in ("stage","schedule","layouts","arms","ranks","reference_run","round","decision","cpu_parents"):
            assert prev_cfg[k]==cfg[k]


def score(r):
    assert all(type(r[k]) is float and math.isfinite(r[k]) for k in ("score","yes","no"))
    assert r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0
    for k in ("position_hash","initial_hash","input_sha"):
        assert re.fullmatch("[a-f0-9]{64}",r[k])


def verify_group(row,sig,proof,results,pos,qpos,sched):
    assert set(proof)==set(p.LAYOUTS)
    assert [r["arm"] for r in results]==p.ARMS
    assert all(row[k]==v for k,v in sig.items())
    assert sig["text_rows"]==37 and sig["grid"]==[24,24] and sig["n"]==576
    text=location(pos,qpos,[])
    hidden,states,read={}, {}, {}
    different=0
    for layout,model in p.LAYOUTS.items():
        old=row["layouts"][layout]
        parent=proof[layout]
        assert set(parent)==set(VALUES) and old["arm"]==model
        score(parent)
        assert all(parent[k]==old[k] for k in ("score","yes","no","position_hash"))
        assert parent["exit_text_sha"] is None and parent["initial_hash"]==parent["position_hash"]
        ids=old["selected"] if layout!="F" else list(range(576))
        assert parent["position_hash"]==location(pos,qpos,ids)
        key=parent["initial_hash"]
        assert hidden.setdefault(key,parent["input_sha"])==parent["input_sha"]
        assert read.setdefault((key,28),(parent["yes"],parent["no"]))==(parent["yes"],parent["no"])
    for r in results:
        a=r["arm"]
        l,m=r["layout"],r["mode"]
        spec=sched[a]
        parent=proof[l]
        old=row["layouts"][l]
        assert p.arm(l,m)==a==r["readout_arm"] and r["schedule"]==spec
        assert all(r[k]==row[k] for k in ("id","role","sha256")) and all(r[k]==v for k,v in sig.items())
        assert all(r[k]==old[k] for k in ("branch","action"))
        assert r["selected"]==[] and r["hit"] is r["defect"] is r["coverage"] is None
        score(r)
        keep=sorted(old["order"][:spec["visual"]]) if l!="F" else list(range(576))
        assert len(keep)==spec["visual"] and keep==r["initial_cells"]
        assert all(type(j) is int for j in r["initial_cells"])
        start=location(pos,qpos,keep)
        assert r["initial_hash"]==start and hidden.setdefault(start,r["input_sha"])==r["input_sha"]
        h=r["exit_text_sha"]
        tup=(start,spec["cut"])
        if spec["cut"]<28:
            assert start==parent["position_hash"] and r["position_hash"]==text
            assert re.fullmatch("[a-f0-9]{64}",h) and states.setdefault(tup,h)==h
        else:
            assert start==r["position_hash"] and h is None
        answer=r["yes"],r["no"]
        assert read.setdefault(tup,answer)==answer
        different+=int(answer!=(old["yes"],old["no"]))
    return different


def canonical(proof,batch,audit):
    from depth_worker import expected_calls
    assert proof["observed"]=={l:digest(expected_calls(l,audit)) for l in p.LAYOUTS}
    return digest([{k:v for k,v in proof.items() if k!="observed"}]+batch)


def repeated(cfg):
    from study import info
    from verify_run import readlines
    prior={}
    if cfg["repeat_parent"]:
        root,_,_,files=info(cfg["repeat_parent"])
        for path in files:
            path=Path(path)
            if path.name!="predictions.jsonl":
                continue
            proof=path.with_name("parents.jsonl")
            f=get(path.parent/"done.json")
            assert f["files"][str(proof)]["sha256"]==sha(proof)
            it=readlines(path)
            for m in readlines(proof):
                sid=m["id"]
                assert sid not in prior
                prior[sid]=canonical(m,[next(it) for _ in p.ARMS],True)
            assert next(it,None) is None
    assert len(prior)==dict(smoke=0,regression=6,complete=72)[cfg["level"]]
    return prior


def check(root,f):
    import depth_source
    from verify_run import readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg)
    data=rows(cfg["samples"])
    n=len(data)
    assert n==dict(smoke=6,regression=72,complete=12221)[cfg["level"]]
    cache=get_cache(cfg["reference_run"])
    lookup=depth_source.load(R/cfg["ranks"],{s["id"] for s in data})
    prior=repeated(cfg)
    repeat=len(prior)
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    different=0
    for i,path in enumerate(files):
        part=sorted(data[i::len(files)],key=product)
        k=len(part)
        d=get(path.parent/"done.json")
        proof=path.with_name("parents.jsonl")
        assert set(d["files"])=={str(path),str(proof)} and d["arms"]==p.ARMS
        assert d["images"]==k and d["rows"]==k*15 and d["primary_forwards"]==k*18
        assert d["parent_matches"]==k*3 and d["audit"]==cfg["audit"]
        assert d["extra_forwards"]==int(cfg["audit"])*k*18
        assert d["lm_blocks"]==(378+504*int(cfg["audit"]))*k
        assert d["id_hash"]==digest([s["id"] for s in part])
        outputs=readlines(path)
        first=part[0]["id"]
        pos,qpos=original(first,cache[first])
        for s,m in zip(part,readlines(proof),strict=True):
            sid=s["id"]
            row=lookup.pop(sid)
            sig=cache[sid]["signature"]
            assert m["id"]==sid and m["source"]==digest(row)
            assert m["cache_sha"]==cache[sid]["file"] and cache[sid]["image"]==s["sha256"]
            assert all(row[key]==s[key] for key in ("id","role","sha256"))
            assert all(sig[key]==cache[first]["signature"][key] for key in KEYS)
            batch=[next(outputs) for _ in p.ARMS]
            different+=verify_group(row,sig,m["parents"],batch,pos,qpos,cfg["schedule"])
            key=canonical(m,batch,cfg["audit"])
            if sid in prior:
                assert prior.pop(sid)==key
        assert next(outputs,None) is None
    assert not prior and not lookup
    return dict(images=n,predictions=15*n,primary_forwards=18*n,extra_forwards=int(cfg["audit"])*18*n,
                parent_matches=3*n,repeated=repeat*15,changed_vs_parent=different,
                lm_blocks=(378+504*int(cfg["audit"]))*n,schedule=cfg["schedule"])
