"""D128. Normal-frequency offsets: lineage, exact order checks and whole-group placebos."""
from __future__ import annotations
import csv
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import paired as p
from paired import check
import scale_oracle as oracle


AG,R,U,M,P=oracle.SIMPLE,oracle.GATE,"uniform","merger-only","P61-160510"
SCORE={AG:("S03",AG),R:("S66","r66_typical_uen_mad"),U:("S01",U),M:("S01",M),P:("S01",P)}
NEW=("ag_prior","uniform_prior","ag_reverse","ag_half","ag_hfirst")
EXPOSURE={NEW[0]:AG,NEW[1]:U}
SITES=("both","A","calibration")
METRICS={"tiny_recall":("tiny_tp","tiny"),"recall":("tp","positive"),"fpr":("fp","normal")}
SETS=("VisA","MVTec")
TABLES=("quality","pairs","products","leave_product","fits","draws","shuffle","status")


def config(name="D128"):
    base=oracle.config()
    return dict(base,name=name,program="prior_protocol.py",decision="records/D128.md",
                parents=base["parents"]+["R01","S01","D127"],pred=base["pred"]+["R01"],
                resamples=p.REPS,code=base["code"]+["prior_effects.py","test_prior_effects.py","PRIOR_EFFECTS.md",
                "scale_oracle.py","test_prior_protocol.py","carrier_source.py","STATS.md","records/D127.md"],
                outputs=["summary.json",*(k+".csv" for k in TABLES)])


def inputs(st,state):
    import action_matrix as am
    from carrier_source import stream
    rows=oracle._inputs(st,state)
    items={r["id"]:r for r in rows}
    seen={}
    for tag,arms in (("R69",[R]),("R01",[U,M,P])):
        root,f,s,_=st.info(tag)
        check(s["receipt"]==state["receipts"][tag] and f["samples"]==state["samples"],"identity")
        for r in stream(tag,arms):
            sid,a=r["id"],r["arm"]
            v=items[sid]
            check(all(v[k]==r[k] for k in ("id","sha256","role")),"source mismatch")
            sig=tuple(r[k] for k in am.KEYS)
            check(seen.setdefault(sid,sig)==sig and r["n"]==576 and r["grid"]==[24,24],"control prompt")
            check(r["k"]==len(set(r["selected"]))==192 and sorted(r["order"])==r["selected"]
                  and len(r["selected"])==192 and 0<=min(r["selected"])<=max(r["selected"])<576,"cells")
            check(math.isfinite(r["score"]) and r["score"]==r["yes"]-r["no"],"control log score")
            if a==R:
                check(v[a]==r["score"] and v["branch"]==r["branch"],"R69 identity")
            else:
                check(a not in v,"duplicate score")
                v[a]=r["score"]
    check(all(set(SCORE)<=r.keys() for r in rows) and len(seen)==12221,"control coverage")
    return rows


def ordinal(x,delta):
    # Compress all possible low and high values to exact ordered integer keys.
    vals=[Fraction(float(u)) for u in x]
    shift=Fraction(float(delta))
    both=[vals,[u+shift for u in vals]]
    rank={a:i for i,a in enumerate(sorted(set(both[0]+both[1])))}
    return np.asarray([[rank[u] for u in col] for col in both],dtype=np.int64)


def paths(values,n,gates,y,tiny,other,ref):
    """Real first, then 99 matching-sized swaps. Return counts and paired movements."""
    now=gates[0]
    check(gates.dtype==bool and gates.shape[1]==len(values) and np.isfinite(values).all(),"input layout")
    check(all(np.all(v.sum(1)==v[0].sum()) for v in (gates[:,:n],gates[:,n:])),"role counts")
    nh=int(now[:n].sum())
    shift=math.log((n-nh+.5)/(nh+.5))
    low,high=ordinal(values,shift)
    decisions=np.where(gates,high,low)
    j=n-1-n//20
    cuts=np.partition(decisions[:,:n],j,axis=1)[:,j,None]
    a=decisions[:,n:]
    real=a[0]>cuts[0]
    residual=(int((real!=ref).sum()),int((real!=other).sum()))
    calls={"both":a>cuts,"A":a>cuts[0],"calibration":a[0]>cuts}
    fields={}
    for name,mask in (("tiny",tiny),("abnormal",y),("normal",~y)):
        correct=~real if name=="normal" else real
        for key,results in calls.items():
            changed=results!=real
            fields[key,name]=np.stack([(results & mask).sum(1),
                                       (changed & mask & correct).sum(1),
                                       (changed & mask & ~correct).sum(1)],axis=1)
    return fields,residual


def shuffles(rows,quality,draws,seed,stop):
    rng=np.random.default_rng(seed)
    observations,summary,distances=[],[],{}
    for ds,part in sorted(p.bucket(rows,lambda r:r["dataset"]).items()):
        stats={}
        moved=np.zeros((draws+1,2),dtype=np.int64)
        for name,items in sorted(p.bucket(part,lambda r:r["product"]).items()):
            stop()
            original=oracle._group(items,rng,draws,(ds,name),[])
            x,n,y,tiny,ref=original["data"]
            gates=original["gates"][1:]
            moved+=np.column_stack(((gates[:,n:]!=gates[0,n:]).sum(1),(gates[:,:n]!=gates[0,:n]).sum(1)))
            ordered=sorted(items,key=lambda z:(z["role"]=="A",z["group_id"],z["id"]))
            check(len(ordered)==len(x) and all(z[AG]==v and (z["branch"]=="H")==h
                  for z,v,h in zip(ordered,x,gates[0],strict=True)),"group order")
            for arm,control in EXPOSURE.items():
                scores=np.asarray([z[control] for z in ordered])
                check(np.isfinite(scores).all(),"missing log scores")
                raw=scores[n:]>np.partition(scores[:n],n-1-n//20)[n-1-n//20]
                fields,residual=paths(scores,n,gates,y,tiny,raw,ref)
                distances.setdefault((ds,arm),np.zeros(2,dtype=np.int64))[:] += residual
                for k,value in fields.items():
                    stats.setdefault((arm,*k),np.zeros_like(value))[:] += value
        for (arm,site,kind),v in stats.items():
            metric={"tiny":"tiny_tp","abnormal":"tp","normal":"fp"}[kind]
            real=int(v[0,0])
            check(real==quality[ds,arm][metric] and not v[0,1:].any(),"ordinal score versus full paired score")
            delta=real-v[1:,0]
            check(np.array_equal(delta*(1 if kind!="normal" else -1),v[1:,1]-v[1:,2]),"paired sign")
            head=dict(dataset=ds,arm=arm,site=site,kind=kind,actual=real)
            for j,(val,saved,lost) in enumerate(v[1:],1):
                observations.append(dict(**head,draw=j,swapped=int(val),delta=int(real-val),
                    rescued=int(saved),lost=int(lost),changed_A=int(moved[j,0]) if site!="calibration" else 0,
                    changed_cal=int(moved[j,1]) if site!="A" else 0))
            summary.append(dict(**head,draws=draws,median=float(np.median(delta)),lo=int(delta.min()),hi=int(delta.max()),
                                mean_saved=float(v[1:,1].mean()),mean_lost=float(v[1:,2].mean())))
    return observations,summary,distances


def guard(a,b):
    return all(100*(a[k]-b[k])*(1 if k!="fp" else -1) >= -(1 if k=="fp" else 2)*a[n]
               and a[n]==b[n] for k,n in METRICS.values())


def admission(quality,distances,upper):
    def hits(a,b):
        return all(guard(quality[d,a],quality[d,b]) for d in SETS)
    def gain(a,b):
        return sum((Fraction(50*(quality[d,a]["tiny_tp"]-quality[d,b]["tiny_tp"]),quality[d,a]["tiny"])
                    for d in SETS),Fraction())
    out=[]
    for a in EXPOSURE:
        tests={k:hits(a,b) for k,b in (("vs_r69",R),("vs_p61",P),("vs_merger",M),("vs_ag",AG),("vs_main",NEW[0]))}
        delta=gain(a,AG)
        for d in SETS:
            v,r=quality[d,a],quality[d,R]
            cost=max(0,v["fp"]-r["fp"])+max(0,r["tp"]-v["tp"])
            distance,changed=map(int,distances[d,a])
            witness=upper[d]
            ok=a==NEW[0]
            if ok:
                check(distance>=int(witness["min_mismatch"]) and cost>=int(witness["min_cost"]),"oracle bound")
                if not cost:
                    check(int(witness["feasible"]) and v["tiny_tp"]<=int(witness["max_tiny"]),"oracle tiny bound")
            out.append(dict(dataset=d,arm=a,**tests,tiny_gain_equal_vs_ag=float(delta),
                points=all(tests.values()) and delta>=2,raw_cost=cost,tiny_gain_hits_vs_r69=v["tiny_tp"]-r["tiny_tp"],
                matches_counts=not cost and v["tiny_tp"]>=r["tiny_tp"],mismatch_r69=distance,
                mismatch_base=changed,oracle_distance=int(witness["min_mismatch"]) if ok else None,
                oracle_tiny=int(witness["max_tiny"]) if ok and int(witness["feasible"]) else None))
    return out

def validate(st,state,tables):
    """Check all unmodified decisions against a separate previous implementation."""
    def read(tag,key):
        with st.path_for(tag,"out/"+key+".csv").open() as f:
            return list(csv.DictReader(f))
    def totals(historical,calculated):
        for key,(a,n) in METRICS.items():
            check(historical["numerator"][key]==calculated[a] and historical["denominator"][key]==calculated[n],
                  "original counts")
    products={(r["dataset"],r["product"],r["arm"]):r for r in tables["products"]}
    quality={(r["dataset"],r["arm"]):r for r in tables["quality"]}
    check(len(products)==len(tables["products"])==270 and len(quality)==len(tables["quality"])==20,"coverage")
    fits={p.product(r):r for r in tables["fits"]}
    check(len(fits)==len(tables["fits"])==27,"calibration fits")
    for a,(tag,alias) in SCORE.items():
        scores=st.get(st.path_for(tag,"out/summary.json"))
        check(scores["split"]=="A" and scores["seed"]==p.SEED and scores["resamples"]==p.REPS,"score protocol")
        for ds in SETS:
            old,=[v for v in scores["quality"] if (v["arm"],v["dataset"])==(alias,ds)]
            q=quality[ds,a]
            totals(old,q)
            for k in METRICS:
                for col in ("point","lo","hi","valid"):
                    check(math.isclose(old[k][col],q[k+"_"+col],abs_tol=1e-9),"historical interval")
        detail=st.get(st.path_for(tag,"out/details.json"))
        unseen=set(fits)
        for v in detail["products"]:
            key=p.product(v)
            unseen.remove(key)
            z=products[(*key,a)]
            check(float.fromhex(z["cut_hex"])==v["thresholds"][alias]["point"]
                  and v["calibration"]==fits[key]["n"],"historical calibration")
            old,=[r for r in v["quality"] if r["arm"]==alias]
            totals(old,z)
        check(not unseen,"missing product")
        del detail
    anchor={(r["dataset"],r["metric"]):r for r in read("D120","pairs")
            if (r["candidate"],r["reference"])==(R,AG)}
    for r in tables["pairs"]:
        if (r["candidate"],r["reference"])!=(R,AG):
            continue
        z=anchor.pop((r["dataset"],r["metric"]))
        for k in ("point","lo","hi","valid"):
            check(abs(r[k]-float(z[k]))<=1e-4,"D120 interval")
        if r["dataset"]!="equal":
            for k in ("n","rescued","lost","both_correct","both_wrong"):
                check(r[k]==int(z[k]),"D120 matched images")
    check(not anchor,"incomplete D120 check")
    source=st.get(st.path_for("D127","out/summary.json"))
    check(source["draws"]==oracle.DRAWS and source["seed"]==oracle.SEED and source["samples"]==state["samples"]
          and all(state["receipts"][tag]==v for tag,v in source["parents"].items()),"D127 lineage")
    controls={(r["dataset"],int(r["draw"])):(int(r["changed_A"]),int(r["changed_cal"]))
              for r in read("D127","draws") if r["gate"]=="shuffle"}
    check(len(controls)==len(SETS)*oracle.DRAWS,"D127 reference draws")
    for r in tables["draws"]:
        moved=controls[r["dataset"],r["draw"]]
        check((r["changed_A"],r["changed_cal"])==(moved[0] if r["site"]!="calibration" else 0,
               moved[1] if r["site"]!="A" else 0),"D127 gate swaps")
    upper={r["dataset"]:r for r in read("D127","compact") if r["gate"]=="real"}
    return upper


def main(path):
    import prior_effects as stats
    import study as st
    from tables import output
    path=Path(path)
    state=st.get(path)
    check(state["config"]==config(state["name"]) and tuple(stats.NEW)==NEW
          and set(stats.BASE)==set(SCORE) and tuple(stats.METRICS)==tuple(METRICS),"design drift")
    rows=inputs(st,state)
    result=stats.evaluate(rows,stop=st.check_stop)
    quality={(z["dataset"],z["arm"]):z for z in result["quality"]}
    draws,mix,dist=shuffles(rows,quality,oracle.DRAWS,oracle.SEED,st.check_stop)
    result.update(draws=draws,shuffle=mix)
    upper=validate(st,state,result)
    result["status"]=admission(quality,dist,upper)
    check(set(result)==set(TABLES),"unregistered output")
    st.check_stop()
    out=path.parent/"out"
    out.mkdir()
    for key,values in result.items():
        output(out,key,values)
    p.write(out/"summary.json",dict(split="A",seed=p.SEED,draws=oracle.DRAWS,resamples=p.REPS,
        parents=state["receipts"],samples=state["samples"],tables={k:len(v) for k,v in result.items()},
        checks=list(SCORE)+["D120","D127"],objective="readout_diagnostic"))


def export(tag="D128"):
    from reference_tables import Export
    ex=Export(tag)
    meta=ex.source(tag,"summary.json")
    check(meta["split"]=="A" and meta["draws"]==oracle.DRAWS and meta["objective"]=="readout_diagnostic",
          "unexpected study")
    for key in TABLES:
        values=ex.source(tag,key+".csv")
        check(len(values)==meta["tables"][key],"table length")
        if key=="draws":
            continue
        if key=="leave_product":
            values=[r for r in values if r["candidate"] in EXPOSURE and r["reference"] in SCORE]
        ex.add(key,values)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
