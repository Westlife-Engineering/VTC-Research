"""Checks specific to frozen one-factor designs. Runs only after all workers have exited."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import struct
from hashlib import sha256
from control import R, get, sha, digest, put
from runio import rows, product
from verify_run import readlines

M="merger-only"
P="P61-160510"
VISUAL=("id","sha256","role","k","visual_hash","ids_hash","position_hash_full","mask_hash","grid")
OUTPUT=("score","yes","no","position_hash")
EVIDENCE=("selected","order","defect","hit","coverage",*OUTPUT)


def same(a,b,keys):
    for key in keys:
        assert a[key]==b[key],(a["id"],a["arm"],b["arm"],key)


def baseline(ids,tag="R01",extra=()):
    desired={"ag",M,*extra}
    from study import select_paths
    table={sid:{} for sid in ids}
    for path in select_paths([tag]):
        for x in readlines(path):
            name=x["arm"]
            sid=x["id"]
            if sid not in table or name not in desired:
                continue
            assert name not in table[sid]
            table[sid][name]=x
    assert all(set(v)==desired for v in table.values())
    return table


def eq_or_fail(a,b):
    same(a,b,VISUAL)
    if a["selected"]==b["selected"]:
        same(a,b,OUTPUT)


def risk_check(arm,current,prior,permutation):
    assert arm=="shuffle" and current["original_r"]==prior["r"] and current["r"]==permutation
    assert current["steps"]==current["k"] and current["order"][0]==prior["order"][0]
    if current["r"]==prior["r"]:
        same(current,prior,EVIDENCE)


def dynamic(arm,current,prior,merged):
    assert current["maps_sha"]==merged["maps_sha"]
    assert current["order"][:2]==prior["order"][:2]
    t=current["risk_trace"]
    prefix=min(current["k"],72)
    assert t["prefix"]==prefix
    assert t["prefix_sha"]==sha256(struct.pack("<"+"q"*prefix,*current["order"][:prefix])).hexdigest()
    assert t["r_first"]==prior["r"] and t["denominator"]==2*current["references"]
    assert 2<=t["j_last"]<=current["k"] and 0<=t["r_changes"]<=current["k"]-2
    assert t["used_last"]=={"recur_2":2,"recur_j":t["j_last"],"recur_t":current["k"]}[arm]
    if arm=="recur_2":
        assert t["r_changes"]==0 and t["r_last"]==prior["r"]
    if t["r_changes"]==0:
        same(current,prior,EVIDENCE)


def reduced_check(arm,current,prior,merged,n,seen,meta):
    from reduced import SPECS
    s=SPECS[arm]
    m=min(s.search,n);h=min(s.risk,n)
    assert current["search_n"]==m and current["risk_n"]==h
    assert current["search_reduced"]==(m<n) and current["risk_reduced"]==(h<n)
    # Match the preflight CPU inspection of each actual physical bank and its statistics.
    assert current["bank_signature"]==digest(dict(meta,pinned=True))
    assert current["resident_bytes"]==meta["resident_bytes"]
    if current["route_reused"] or current["search_reused"]:
        assert current["bank_bytes"]==0
        assert (meta["merger_sha"],m) in seen
        if current["route_reused"]:
            previous=seen[("route",current["bank_signature"])]
            same(current,previous,(*EVIDENCE,"action","branch","x","steps"))
    else:
        assert current["bank_bytes"]==m*576*3584*2+(4608 if current["branch"]=="B" else 0)
    if m==n:
        assert current["maps_sha"]==merged["maps_sha"]
    seen.setdefault(("route",current["bank_signature"]),current)
    key=(meta["merger_sha"],m)
    local=(current["maps_sha"],current["second"])
    assert seen.setdefault(key,local)==local
    if s.base=="ag":
        assert current["original_r"]==current["r"] and current["steps"]==current["k"]
        assert 0<=current["r"]<=1 and abs(2*h*current["r"]-round(2*h*current["r"]))<1e-10
        assert seen.setdefault((key,"first"),current["order"][0])==current["order"][0]
        if m==n:
            assert current["order"][0]==prior["order"][0]
        if m==n and h==n:
            assert current["r"]==prior["r"]
            same(current,prior,EVIDENCE)
    else:
        assert s.base==M and m==h
        if m==n:
            same(current,merged,(*EVIDENCE,"action","branch","steps","x","signals","tracks"))


def surgical(arm,x,truth):
    from surgery import SPECS
    base,cut=SPECS[arm]
    assert x["base"]==base and x["intervention"]==cut
    same(x,truth,(*VISUAL,"branch","signals","maps_sha"))
    branch=x["branch"]
    rank=truth["action"]=="X_OO_8_FR"
    collapsed=branch=="U" and cut in {"coverage","rc","residual","both"}
    assert x["collapsed"]==collapsed and x["dual"]==(branch=="U" and not collapsed)
    assert x["local_used"]==(branch=="B" and cut!="local")
    if collapsed:
        assert x["action"]=="X_OO_8_FR" and x["x"]==0 and x["steps"]==x["k"]
    else:
        same(x,truth,("action","x","tracks","steps"))
    assert x["weight"]=={"L":2,"B":4,"U":8}[branch]
    linear=truth["action"]=="X_RO_2_LR"
    schedule=("off" if branch=="B" or cut in ("coverage","both")
              else "linear" if linear and cut!="schedule" else "fixed")
    distance=branch=="L" and cut not in ("rd","residual","both","rd_lr" if linear else "rd_fo")
    cover=(linear or rank) and cut not in ("rc","coverage","both","residual")
    assert x["schedule"]==schedule and x["residual_distance"]==distance and x["residual_cover"]==cover
    assert x["residual_used"]==(distance or cover or x["dual"])
    if not distance and not cover and not x["dual"]:
        assert cut not in ("both","residual") or not x["residual_used"]
    affected={"identity":False,"local":branch=="B","rd_fo":branch=="L" and not linear,
              "rd_lr":linear,"rd":branch=="L","schedule":linear,"rc":linear or rank,
              "residual":branch=="L" or rank,"coverage":branch!="B","both":branch!="B"}
    if not affected[cut]:
        same(x,truth,EVIDENCE)


def audit(root,f):
    from study import path_for
    cfg=f["config"];arms=cfg["arms"];ext=cfg.get("extension")
    if ext and ext not in ("recursive","surgery","reduced"):
        import importlib
        assert ext.isidentifier() and ext+".py" in cfg["code"] and ext+".py" in f["code"]
        assert sha((Path(__file__).resolve().parent / (ext+".py")))==f["code"][ext+".py"]
        return importlib.import_module(ext).audit(root,f)
    data={s["id"]:s for s in rows(cfg["samples"])}
    parent=baseline(data,cfg.get("check_parent","R01"),[P] if ext=="surgery" else [])
    merged=get(R/"bank/certified.json")["products"]
    size={p:get(R/"bank"/p/"verified.json")["fields"]["merger"]["shape"][0]//576 for p in merged}
    extra={}
    if "shuffle" in arms:
        assert R/cfg["shuffle"]==path_for("D01s","out/shuffle.json")
        extra=get(R/cfg["shuffle"])
        assert set(extra)==set(data)
    if ext=="reduced":
        from reduced import config
        assert config()==cfg["support_plan"]
        extra=get(path_for("D03","out/material.json"))
    counts=Counter();diff=Counter();order=Counter();fixed=Counter()
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        records=readlines(file)
        for line in records:
            assert line["arm"]==arms[0]
            sid=line["id"]
            ag=parent[sid]["ag"];mer=parent[sid][M]
            name=product(data[sid])
            seen={}
            for i,arm in enumerate(arms):
                x=line if i==0 else next(records)
                assert x["arm"]==arm and x["id"]==sid
                eq_or_fail(x,ag);eq_or_fail(x,mer)
                ref=mer if arm==M or arm.startswith("merger_") else ag
                if arm==P or arm.startswith("sp_"):
                    ref=parent[sid][P]
                elif arm.startswith("sm_"):
                    ref=mer
                if arm in ("ag",M,P):
                    same(x,ref,(*EVIDENCE,"action","branch","steps","x"))
                elif arm=="shuffle":
                    risk_check(arm,x,ag,extra[sid])
                elif ext=="reduced":
                    reduced_check(arm,x,ag,mer,size[name],seen,extra[name][arm])
                elif ext=="surgery":
                    surgical(arm,x,ref)
                elif ext=="recursive":
                    assert x["references"]==size[name]
                    assert seen.setdefault("distance",x["distance_sha"])==x["distance_sha"]
                    if arm!="recur_2":
                        assert seen.setdefault("table",x["reference_sha"])==x["reference_sha"]
                    dynamic(arm,x,ag,mer)
                else:
                    raise ValueError(arm)
                counts[arm]+=1
                diff[arm]+=int(x["selected"]!=ref["selected"])
                order[arm]+=int(x["order"]!=ref["order"])
                fixed[arm]+=int(x["score"]==ref["score"])
    assert counts==dict.fromkeys(arms,len(data))
    put(root/"arm_checks.json",dict(rows=counts,different_sets=diff,different_order=order,same_score=fixed))
    return {"arm_checks":sha(root/"arm_checks.json"),"arm_rows":sum(counts.values())}
