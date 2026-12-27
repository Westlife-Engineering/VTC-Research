"""Collect counterfactuals without passing any intervention result to a decision rule."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import sys

import carrier_contrast
from carrier_source import R,M,F,NAMES,thresholds,originals,tables_to_csv
from carrier_verify import ARMS
from control import get,put,digest
from runio import rows,product
from study import path_for,select_paths,check_stop
from verify_run import readlines
import swap_effects

TABLES={"R110":carrier_contrast.TABLES,
        "R111":("actual","effects","intervals","leave_one","exclusive","balance")}
METRICS={"tiny":"tiny_recall","anomaly":"recall","normal":"fpr"}


def config(name,study,index,job,score):
    assert study in TABLES and bool(score)==(study=="R110")
    pred=["R01","R69",job]
    return dict(name=name,kind="analysis",program="carrier_effects.py",decision="records/"+study+".md",
                parents=[*pred,index,"S01","S66"]+([score] if score else []),pred=pred,
                samples=["A","calibration"],seed=42,resamples=2000,job=job,study=study,index=index,score=score,
                code=["carrier_contrast.py","swap_effects.py","carrier_source.py","carrier_verify.py",
                      "test_carrier.py","stage_carrier.py","paired.py","test_paired.py","STATS.md",
                      "CARRIER_CONTRAST.md","SWAP_EFFECTS.md","test_carrier_contrast.py","test_swap_effects.py",
                      "mosaic_verify.py"],reserve_bytes=200_000_000,
                outputs=["summary.json",*(k+".csv" for k in TABLES[study])])


def load(cfg):
    data=rows(["A","calibration"])
    assert len(data)==12221
    raw=originals(data)
    side=defaultdict(dict)
    for p in select_paths([cfg["job"]]):
        check_stop()
        for r in readlines(p):
            sid=r["id"]
            assert sid in raw and all(raw[sid][R][k]==r[k] for k in ("role","sha256"))
            if cfg["study"]=="R110":
                key=r["arm"]
                assert key in ARMS and key not in side[sid] and r["gate"]==raw[sid][R]["branch"]
                if r["source"] in ("M","R"):
                    a=raw[sid][NAMES[r["source"]]]
                    assert r["selected"]==a["selected"] and r["position_hash"]==a["position_hash"]
                side[sid][key]=r["score"]
            else:
                assert r["role"]=="A" and sid not in side and r["branch"]==raw[sid][R]["branch"]
                for k,a in NAMES.items():
                    assert all(r["base"][k][t]==raw[sid][a][t] for t in ("yes","no","score","position_hash"))
                side[sid]=[{k:w[k] for k in ("arm","scope","donor","status","allowed_n","hit_n","pool_n",
                            "treated_sq","control_sq","mismatch_sq","max_gap","treated_score","control_score")}
                           for w in r["swap"]]
    result=[]
    for s in data:
        sid=s["id"]
        value={k:s[k] for k in ("id","dataset","product","role","group_id","label","tiny")}
        cf=raw.pop(sid)
        value["branch"]=cf[R]["branch"]
        if cfg["study"]=="R110":
            obs=side.pop(sid)
            assert set(obs)==set(ARMS)
            value.update(qR=cf[R]["score"],qM=cf[M]["score"],same_layout=cf[R]["selected"]==cf[M]["selected"])
            for k in ("0R","0M","1R","1M"):
                value["d"+k]=obs["c110_D"+k]
            for j in (0,1):
                a="c110_T"+str(j)
                assert obs[a]==obs[a+value["branch"]]
        else:
            value.update(base={k:cf[a]["score"] for k,a in NAMES.items()},
                         swap=side.pop(sid) if s["role"]=="A" else [])
        result.append(value)
    assert not raw and not side
    return result


def verify_layout(tables,score):
    s=get(path_for(score,"out/summary.json"))
    detail=get(path_for(score,"out/details.json"))
    assert s["split"]=="A" and s["resamples"]==2000 and s["seed"]==42
    cuts,points=thresholds()
    ordered={(product(row),a):t["point"] for row in detail["products"] for a,t in row["thresholds"].items()}
    assert all(ordered[k]==v for k,v in cuts.items())
    observed={(v["dataset"],v["arm"]):v["numerator"] for v in s["quality"]}
    assert all(observed[k]==v for k,v in points.items())
    for r in tables["thresholds"]:
        name=product(r)
        pre="" if r["content"]=="Q" else "c110_"+r["content"]
        for key in ("R","M"):
            assert r[key.lower()]==ordered[name,pre+key if pre else NAMES[key]]
    interaction={(r["dataset"],r["factorial"]):r for r in s["effects"] if r["effect"]=="interaction"}
    count=0
    for r in tables["contrasts"]:
        if r["mode"]!="own" or r["kind"] not in METRICS:
            continue
        v=interaction[r["dataset"],r["donor"]][METRICS[r["kind"]]]
        assert r["valid"]==v["valid"]
        for k,t in (("point","delta"),("lo","delta_lo"),("hi","delta_hi")):
            assert math.isclose(v[k],r[t],abs_tol=1e-9), (k,t,v,r)
        count+=1
    assert count==12
    pairs={(r["dataset"],r["candidate"],r["reference"]):r["transitions"] for r in s["pairs"] if r["dataset"] in ("VisA","MVTec")}
    paired_rows=0
    for r in tables["transitions"]:
        if r["branch"]!=r["same_layout"] or r["branch"]!="*" or r["mode"]!="own" or r["kind"] not in METRICS:
            continue
        t=METRICS[r["kind"]]
        q=pairs[r["dataset"],R,M][t]
        pre="c110_"+r["donor"]
        d=pairs[r["dataset"],pre+"R",pre+"M"][t]
        assert (r["q_rescued"],r["q_lost"],r["n"])==(q["rescued"],q["lost"],q["n"])
        assert (r["d_positive"],r["d_negative"],r["n"])==(d["rescued"],d["lost"],d["n"])
        paired_rows+=1
    assert paired_rows==12
    return dict(thresholds=len(tables["thresholds"])*2,paired_intervals=count,transitions=paired_rows)


def verify_swaps(tables,index):
    cuts,points=thresholds()
    for row in tables["actual"]:
        a=NAMES[row["arm"]]
        if row["product"]=="*":
            ref=points[row["dataset"],a]
            for k,t in (("fp","fpr"),("tp","recall"),("tiny_tp","tiny_recall")):
                assert row[k]==ref[t]
        else:
            assert cuts[product(row),a]==row["cut"]
    totals=get(path_for(index,"out/summary.json"))["totals"]
    bounds={(r["dataset"],r["size"]):r for r in totals}
    for r in tables["exclusive"]:
        b=bounds[r["dataset"],"anomaly" if r["size"]=="all" else r["size"]]
        k=r["direction"]
        assert (r["n"],r["hit"],r["ok"])==(b[k],b[k+"_any"],b[k+"_matchable"])
    assert len(tables["exclusive"])==24
    return dict(thresholds=len(cuts),endpoints=len(points)*3,bounds=len(tables["exclusive"]))


def main(path):
    state=get(path)
    cfg=state["config"]
    key=cfg["study"]
    assert cfg==config(state["name"],key,cfg["index"],cfg["job"],cfg["score"])
    data=load(cfg)
    check_stop()
    method=carrier_contrast if key=="R110" else swap_effects
    t=method.evaluate(data,seed=cfg["seed"],reps=cfg["resamples"])
    assert set(t)==set(TABLES[key])
    cross=verify_layout(t,cfg["score"]) if key=="R110" else verify_swaps(t,cfg["index"])
    out=path.parent/"out"
    out.mkdir()
    for name,table in t.items():
        assert table
        tables_to_csv(out/(name+".csv"),table)
    put(out/"summary.json",dict(study=key,job=cfg["job"],index=cfg["index"],score=cfg["score"],
        rows=len(data),samples=state["samples"],source=state["receipts"],cross=cross,
        seed=cfg["seed"],resamples=cfg["resamples"],tables={k:len(v) for k,v in t.items()},
        id_hash=digest([r["id"] for r in data])),new=True)


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    ex=Export(tag)
    meta=ex.source(tag,"summary.json")
    if meta["study"]=="R110":
        subset(ex,tag,"contrasts")
        subset(ex,tag,"transitions",lambda v:v["branch"]=="*" or v["same_layout"]=="*")
        subset(ex,tag,"products",lambda v:v["mode"] in ("score","own"))
        subset(ex,tag,"leave_product",lambda v:v["mode"] in ("score","own") and v["kind"]=="tiny")
        subset(ex,tag,"thresholds")
    else:
        subset(ex,tag,"actual")
        subset(ex,tag,"effects")
        subset(ex,tag,"intervals",lambda v:v["measure"].startswith("ct_"))
        subset(ex,tag,"leave_one",lambda v:v["size"]=="tiny",
               keys=["dataset","arm","scope","donor","size","omitted","n","ok","ct_score_ok",
                     "ct_alarm_ok_pp","ct_score_reversed","ct_alarm_reversed"])
        subset(ex,tag,"exclusive")
        subset(ex,tag,"balance")
    subset(ex,meta["index"],"bounds",lambda v:v["product"]=="*" or v["size"]=="tiny")
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
