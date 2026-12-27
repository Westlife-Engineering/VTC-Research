"""Independent checks of selected sets, geometry, normal controls and realized budgets."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import math
import re
import numpy as np

from control import E, R, digest, get, sha
from budget_source import ACTIONS, COMMON, COUNTS, PARENT, foreground, lookup
from budget_anchors import RAW, NORMAL, independent
from mosaic_verify import LEVELS
from runio import rows, product, sha_tensor

# Derived independently by exact rational arithmetic, before seeing any short-prefix scores.
BOUNDS={"VisA":[131,132,132,133,180,84],"MVTec":[105,106,158,159,180,84]}
UNIFORM=[24*y+x for y in (4,12,20) for x in range(24)]
INHERIT=("frontend.py","joint.cpp","joint.py","minimal.cpp","minimal.py","live_cuts.py",
         "binary_gate.py","gate_replay.py","simple_medoid.py","route_arms.py","medoid_router.py",
         "row_memory.py","row_subset.py")
GATE_FIELDS=("branch","action","signals","gate_arm","maps_sha","merger_sha","gram_sha",
             "bank_signature","fit_sha","fits_sha","bank_bytes","residual_used")


def check_lock(parent,frozen=None):
    """Before freezing use live files. Shard and acceptance compare frozen hashes."""
    for key,root,names in (("code",E,INHERIT),("assets",R,parent["config"]["assets"])):
        for name in names:
            path=root/name
            k=name if key=="code" else str(path)
            current=sha(path) if frozen is None else frozen[key][k]
            assert current==parent[key][k],name


def locked_parent(frozen=None):
    from verify_run import state_for
    root,parent,state=state_for("R69")
    assert state["status"]=="verified" and sha(root/"review.json")==state["receipt"]
    cfg=parent["config"]
    assert cfg["arms"][0]==PARENT and cfg["extension"]=="simple_medoid"
    assert cfg["cpu_parents"]==["D22","G66"] and cfg["samples"]==LEVELS["complete"]
    check_lock(parent,frozen)
    return cfg


def validate(cfg,frozen=None):
    from launch import FROZEN
    assert cfg["stage"]=="budget" and cfg["arms"]==RAW and cfg["round"]=="R109"
    assert cfg["size"]==672 and cfg["k"]==0 and cfg["bounds"]==BOUNDS
    assert cfg["normal_match"]["arms"]==NORMAL and "budget_anchors.py" in cfg["code"]
    level=cfg["level"]
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert not cfg["write_cache"] and cfg["cache_run"]==(cfg["reference_run"] if level=="complete" else None)
    assert not cfg.get("reuse_index") and cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert cfg["cpu_parents"][1:]==["D22","G66"] and cfg["ranks"] in cfg["assets"]
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert {"budget_source.py","budget_verify.py","stage_budget.py","simple_medoid.py",
            "worker.py","mosaic_verify.py","partition_verify.py","test_budget.py","study.py"}<=set(cfg["code"])
    prior=cfg["repeat_parent"]
    assert (prior is None)==(level=="smoke")
    assert cfg["requires"]==["R01","R69","TA02"]+([prior] if prior else [])
    parent=locked_parent(frozen)
    assert set(INHERIT)<=set(cfg["code"]) and set(parent["assets"])<=set(cfg["assets"])
    assert all(cfg[k]==parent[k] for k in ("tf32","backend","dtype","size","model","readout"))
    if prior:
        prev=get(FROZEN/(prior+".json"))["config"]
        assert prev["stage"]=="budget" and prev["ranks"]==cfg["ranks"] and prev["arms"]==RAW
        assert prev["level"]==("smoke" if level=="regression" else "regression")


def expected(d,g):
    branch=g["branch"]
    for j,a in enumerate(RAW):
        k=72 if j<3 else BOUNDS[d][j-3]
        side=("L","H","U")[j] if j<3 else branch
        order=UNIFORM if side=="U" else g[side][:k]
        yield a,side,k,order


def verify_gate(row,parent,g,sig):
    """Compare live evidence with 192-step R69, without comparing different-length LM scores."""
    sid=g["id"]
    assert parent["arm"]==PARENT and parent["k"]==192
    assert row["id"]==parent["id"]==sid and all(row[k]==g[k] for k in ("role","sha256"))
    assert all(row[k]==v for k,v in sig.items())
    for k in (*COMMON,*GATE_FIELDS):
        assert digest(row[k])==digest(parent[k]),(sid,k)
    s=row["signals"]
    b=g["branch"]
    assert row["branch"]==b==("H" if s["pool"]>=s["cut"] else "L")
    assert row["action"]==ACTIONS[b] and row["residual_used"] is (b=="L")
    assert row["steps"]==72 and row["tracks"]=={ACTIONS[b]:72}
    assert parent["order"]==g[b] and row["order"]==g[b][:72]


def verify_record(r,s,g,sig,side,k,order):
    assert (s["id"],s["role"],s["sha256"])==(r["id"],r["role"],r["sha256"])==(g["id"],g["role"],g["sha256"])
    assert r["gate"]==g["branch"] and r["branch"]==side and r["action"]==ACTIONS.get(side,"uniform")
    assert r["k"]==len(r["order"])==k and r["order"]==order and r["selected"]==sorted(order)
    assert r["selected"]==sorted(set(order)) and 0<=min(order)<=max(order)<576
    assert all(r[key]==value for key,value in sig.items())
    assert r["score"]==r["yes"]-r["no"] and math.isfinite(r["score"]) and max(r["yes"],r["no"])<=0
    assert r["text_rows"]==37 and r["n"]==576 and r["grid"]==[24,24]
    assert re.fullmatch("[0-9a-f]{64}",r["active_sha"])
    if s["label"]:
        ids,w=s["target"]
        chosen=set(order)
        count=sum(i in chosen for i in ids)
        area=sum(v for i,v in zip(ids,w,strict=True) if i in chosen)/sum(w)
        assert (r["hit"],r["defect"],r["coverage"])==(count,len(ids),area)
    else:
        assert r["hit"] is r["defect"] is r["coverage"] is None


def check(root,f):
    from partition_verify import load_prompt
    from study import select_paths
    from verify_run import readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg,f)
    assert cfg["normal_match"]==independent()
    data=rows(cfg["samples"])
    ranks=lookup(foreground(cfg),[s["id"] for s in data])
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    cache=get_cache(cfg["reference_run"])
    prior={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                key=r["id"],r["arm"]
                assert key not in prior
                prior[key]=r
    audit=cfg["audit"]
    gates={}
    if audit:
        for path in select_paths(["R69"]):
            for r in readlines(path):
                if r["arm"]==PARENT and r["id"] in ranks:
                    assert r["id"] not in gates
                    gates[r["id"]]=r
        assert gates.keys()==ranks.keys()
    verified=set()
    totals=Counter()
    repeated=checked=dupes=count=native=0
    for i,path in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        done=get(path.parent/"done.json")
        gate_path=path.parent/"gates.jsonl"
        logs=[path,gate_path] if audit else [path]
        assert set(done["files"])==set(map(str,logs))
        evidence=readlines(gate_path) if audit else iter(())
        assert done["audit"]==audit and done["arms"]==RAW and done["images"]==len(subset)
        assert done["rows"]==done["primary_forwards"]==len(subset)*len(RAW)
        assert done["id_hash"]==digest([s["id"] for s in subset])
        assert done["direct_routes"]==len(subset)*11*int(audit)
        native+=done["direct_routes"]
        stream=readlines(path)
        for s in subset:
            sid=s["id"]
            g=ranks.pop(sid)
            rec=cache[sid]
            assert rec["image"]==s["sha256"]
            if audit:
                verify_gate(next(evidence),gates.pop(sid),g,rec["signature"])
            cell=i,product(s),s["role"]
            if audit or cell not in verified:
                q,pos,qpos=load_prompt(sid,rec)
                template=sha256(pos.tobytes(order="C")).hexdigest()
                assert pos.shape==(3,1,613) and qpos.shape==(576,)
                verified.add(cell)
                checked+=1
            else:
                q=None
            assert rec["signature"]["position_hash_full"]==template
            seen={}
            for a,side,k,order in expected(s["dataset"],g):
                r=next(stream)
                assert a==r["arm"]==r["readout_arm"]
                verify_record(r,s,g,rec["signature"],side,k,order)
                ids=r["selected"]
                mask=np.ones(613,bool)
                mask[qpos]=False
                mask[qpos[ids]]=True
                assert int(mask.sum())==k+37 and mask[-1]
                assert sha256(pos[:,:,mask].tobytes(order="C")).hexdigest()==r["position_hash"]
                if q is not None:
                    assert sha_tensor(q[ids])==r["active_sha"]
                token=tuple(ids)
                dupes+=int(token in seen)
                ans=(r["yes"],r["no"],r["position_hash"],r["active_sha"])
                assert seen.setdefault(token,ans)==ans
                key=sid,a
                if key in prior:
                    assert prior.pop(key)==r
                    repeated+=1
                count+=1
            if s["role"]=="A":
                totals[s["dataset"],g["branch"]]+=1
        assert next(stream,None) is None and next(evidence,None) is None
    assert not gates
    assert not ranks and not prior and repeated==len(RAW)*dict(smoke=0,regression=6,complete=72)[cfg["level"]]
    if not audit:
        assert all(totals[d,b]==n for d,t in COUNTS.items() for b,n in t.items())
    return dict(images=len(data),predictions=count,primary_forwards=count,repeated=repeated,
                identical_inputs=dupes,cpu_checked=checked,grids=len(verified),direct_routes=native,
                bounds=BOUNDS,short=72,parent_k=192,gate_matches=len(data) if audit else 0)
