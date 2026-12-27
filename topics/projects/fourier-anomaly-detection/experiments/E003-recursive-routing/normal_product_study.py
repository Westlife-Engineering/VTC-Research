"""D136. Check the normal-only product choice against both endpoints and every k-subset."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import action_matrix as am
from carrier_source import tables_to_csv
from control import get,lock,put,digest
from designs import write
import normal_product as npolicy
import paired as p
import product_study as prod
import study as st
import tail_review as prior


EXTRA=("choices","omitted","decisions")
METRICS={"tiny_recall":("tiny_tp","tiny"),"recall":("tp","positive"),"fpr":("fp","normal")}


def config(name="D136"):
    old=prior.config()
    return dict(name=name,program="normal_product_study.py",decision="records/D136.md",kind="analysis",
                parents=[*old["parents"],"D112","D113a","D135"],pred=old["pred"],samples=old["samples"],
                code=[*old["code"],"normal_product.py","NORMAL_PRODUCT.md","test_normal_product.py",
                      "tail_review.py","swap_effects.py","test_normal_product_study.py",
                      "product_study.py","product_ceiling.py","reference_tables.py","carrier_source.py"],
                seed=p.SEED,resamples=p.REPS,reserve_bytes=150_000_000,
                outputs=["summary.json",*[k+".csv" for k in (*npolicy.TABLES,*EXTRA)]])


def inputs(state):
    cfg=state["config"]
    assert cfg==config(state["name"])
    for i,name in enumerate(cfg["parents"]):
        root,old,reg,_=st.info(name)
        assert state["parents"][i]==root.name and state["receipts"][name]==reg["receipt"]
        if name=="D112":
            assert all(state["receipts"][k]==v for k,v in old["receipts"].items())
            assert all(state["code"][k]==old["code"][k] for k in
                       ("paired.py","action_matrix.py","simple_medoid.py","tail_review.py","detector_score.py"))
        if name=="D135":
            assert old["receipts"]["D113a"]==state["receipts"]["D113a"]
            assert all(old["code"][k]==state["code"][k] for k in ("product_study.py","product_ceiling.py"))
    rows,fields,timed,ids=prior.inputs(state)
    data=[]
    for i,s in enumerate(rows):
        assert s["id"]==ids[i]
        row={k:s[k] for k in ("id","group_id","dataset","product","role","label","tiny")}
        row.update(label=int(s["label"]),tiny=bool(s["tiny"]),timed=bool(timed[i]),**{k:float(fields[a][i]) for k,a in prod.ARMS.items()})
        data.append(row)
    assert len(data)==12221 and sum(r["timed"] for r in data)==200
    return data


def check_past(data,t):
    prev={p.product(v):v for v in prod.read_csv("D135","products")}
    cal=defaultdict(list)
    for s in data:
        if s["role"]=="calibration":
            cal[p.product(s)].append(s)
    for v in t["products"]:
        key=p.product(v)
        for k,value in prev.pop(key).items():
            if k not in ("dataset","product"):
                assert v[k]==int(value),(k,value,v[k])
        n=len(cal[key])
        flags={}
        for arm in ("r","x","p"):
            q=sorted((r[arm] for r in cal[key]),reverse=True)[n//20]
            assert q==v[arm+"_cut"]
            flags[arm]={r["id"] for r in cal[key] if r[arm]>q}
            assert len(flags[arm])==v[arm+"_cal_fp"]
        assert v["intersection"]==len(flags["r"]&flags["x"]) and v["union"]==len(flags["r"]|flags["x"])
    assert not prev and len(t["products"])==27
    prev={(r["dataset"],r["arm"],r["metric"]):r for r in prod.read_csv("D113a","quality")}
    seen=0
    for r in t["quality"]:
        if r["arm"] in prod.ARMS:
            old=prev[r["dataset"],prod.ARMS[r["arm"]],r["metric"]]
            assert r["n"]==int(old["denominator"]) and r["count"]==float(old["numerator"])
            for key in ("point","lo","hi"):
                assert math.isclose(r[key],float(old[key]),rel_tol=6e-7,abs_tol=1e-7),(key,r,old)
            assert int(old["valid"])==r["valid"]==p.REPS
            seen+=1
    assert seen==18
    return seen


def base_totals(part,subset):
    arms=["x" if v["product"] in subset else "r" for v in part]
    counts={m:sum(v[a+"_"+m] for a,v in zip(arms,part)) for m in prod.METRICS}
    n=sum(v["normal"] for v in part)
    return {**counts,
            "correct":counts["tp"]+n-counts["fp"],
            "saved_A":sum(v["A"] for a,v in zip(arms,part) if a=="x"),
            "saved_timed":sum(v["timed"] for a,v in zip(arms,part) if a=="x")}


def passes(rows,z):
    for arm in ("r","p"):
        for num,den in METRICS.values():
            diff=z[num]-sum(v[arm+"_"+num] for v in rows)
            n=sum(v[den] for v in rows)
            limit=n if num=="fp" else 2*n
            if 100*(diff if num=="fp" else -diff)>limit:
                return False
    return True

def choices(t):
    out={k:[] for k in EXTRA}
    for ds in sorted({v["dataset"] for v in t["products"]}):
        part=sorted((v for v in t["products"] if v["dataset"]==ds),key=lambda v:v["product"])
        m=len(part)
        k=(m+3)//4
        n=sum(v["A"] for v in part)
        timed=sum(v["timed"] for v in part)
        names=[r["product"] for r in part]
        assert len(set(names))==m and timed>0
        subsets=[set(z) for z in combinations(names,k)]
        points=[base_totals(part,g) for g in subsets]
        guard=[passes(part,z) for z in points]
        assert len(points)==math.comb(m,k)
        expected=sum(w["correct"] for w in points)
        ji={r["product"]:Fraction(r["intersection"],r["union"] or 1) for r in part}
        picks={}
        for arm,sign in (("forward",-1),("reverse",1)):
            ordered=sorted(names,key=lambda name:(sign*ji[name],name))
            picks[arm]=set(ordered[:k])
            for r in part:
                assert 1<=r[arm+"_rank"]<=m and ordered[r[arm+"_rank"]-1]==r["product"]
                assert r[arm+"_selected"]==(r["product"] in picks[arm])
        for arm,other in (("forward","reverse"),("reverse","forward")):
            tag=dict(dataset=ds,arm=arm)
            z=base_totals(part,picks[arm])
            back=base_totals(part,picks[other])
            def correct_margin(sub):
                primary=base_totals(sub,picks[arm])["correct"]
                flip=base_totals(sub,picks[other])["correct"]
                r=base_totals(sub,set())["correct"]
                x=base_totals(sub,set(names))["correct"]
                return primary-flip,m*primary-((m-k)*r+k*x)
            reverse,delta=correct_margin(part)
            assert delta*len(points)==(len(points)*z["correct"]-expected)*m
            row,=[v for v in t["random"] if v["dataset"]==ds and v["candidate"]==arm]
            assert row["delta_num"]==delta and row["correct"]==z["correct"]
            assert math.isclose(row["point"],100*delta/(m*n),abs_tol=1.e-10)
            chosen,=[v for v in t["allocation"] if v["dataset"]==ds and v["arm"]==arm]
            assert set(json.loads(chosen["names"]))==picks[arm] and chosen["k"]==k
            assert chosen["mask"]==sum(1<<i for i,x in enumerate(names) if x in picks[arm])
            for s in ("saved_A","saved_timed"):
                assert chosen[s]==z[s]
            for metric,(col,den) in METRICS.items():
                row,=[v for v in t["quality"] if v["dataset"]==ds and v["arm"]==arm and v["metric"]==metric]
                assert row["count"]==z[col] and row["n"]==sum(v[den] for v in part)
            out["choices"].append(dict(**tag,k=k,total=len(points),feasible=sum(guard),
                feasible_quarter=sum(b and 4*w["saved_timed"]>=timed for b,w in zip(guard,points)),
                higher=sum(w["correct"]>z["correct"] for w in points),
                equal=sum(w["correct"]==z["correct"] for w in points),
                lower=sum(w["correct"]<z["correct"] for w in points),saved_min=min(w["saved_A"] for w in points),
                saved_max=max(w["saved_A"] for w in points),timed_min=min(w["saved_timed"] for w in points),
                timed_max=max(w["saved_timed"] for w in points)))
            stable=True
            for name in names:
                others=[r for r in part if r["product"]!=name]
                a,b=correct_margin(others)
                remain=sum(v["A"] for v in others)
                stable=stable and a>0 and b>0
                out["omitted"].append(dict(**tag,removed=name,n=remain,versus_opposite=a,expected_num_diff=b,
                       opposite_pp=100*a/remain if remain else None,random_pp=100*b/(remain*m) if remain else None,
                       opposite_reversal=a*reverse<0,random_reversal=b*delta<0))
            quarter=4*z["saved_timed"]>=timed
            ok=passes(part,z)
            out["decisions"].append(dict(**tag,**z,n=n,timed=timed,quality_ok=ok,quarter=quarter,
                         extra_correct=z["correct"]-back["correct"],extra_expected=delta/m,
                         stable_correct=stable,point_ok=ok and quarter and reverse>0 and delta>0))
    return out


def main(path):
    state=get(path)
    data=inputs(state)
    st.check_stop()
    t=npolicy.analyze(data,seed=p.SEED,reps=p.REPS,stop=st.check_stop)
    assert set(t)==set(npolicy.TABLES)
    checks=check_past(data,t)
    extra=choices(t)
    for r in extra["choices"]:
        old,=[v for v in prod.read_csv("D135","by_k") if v["dataset"]==r["dataset"] and
              v["rule"]=="guard" and int(v["k"])==r["k"]]
        assert r["feasible_quarter"]==int(old["quarter"])
        assert r["feasible"]==int(old["feasible"]) and r["total"]==int(old["total"])
    t.update(extra)
    st.check_stop()
    out=path.parent/"out"
    out.mkdir()
    for k,items in t.items():
        assert items
        tables_to_csv(out/(k+".csv"),items)
    put(out/"summary.json",dict(seed=p.SEED,resamples=p.REPS,product_counts=27,quality_checks=checks,
        id_hash=digest([r["id"] for r in data]),samples=state["samples"],receipts=state["receipts"],
        tables={k:len(v) for k,v in t.items()}),new=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        write("D136",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        with lock("timing",shared=True):
            tag=sys.argv[2]
            ex=Export(tag)
            ex.source(tag,"summary.json")
            for t in (*npolicy.TABLES,*EXTRA):
                ex.add(t,ex.source(tag,t+".csv"))
            ex.end()
    else:
        main(Path(sys.argv[1]))
