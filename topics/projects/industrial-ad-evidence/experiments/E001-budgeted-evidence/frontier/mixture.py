"""DINO27d. Mean latency matching by mixtures independent of the input.

Use one card and one measurement block at a time. Each fixed predictor
uses its own cut from the same 16 normal images. A mixture chooses a
predictor, never interpolates scores, centers or latency quantiles.
"""
import csv
import warnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from common import expired,save,parent_file
from contrast.score import P
from frontier.live import ADAPTIVE
from frontier.quality import FAMILIES
from scorecard import parents,read,table,metric,dump_metrics

SCENARIOS=(None,.01,.05,.5)
MEASURES=("micro","fp","tp","joint2048","half2048","capture2048",
          "macro_capture2048","joint512","half512","m14","m14_cover2048","roc05")


def mixture_nearest(times,budget):
    """Use only the empirical mean time to choose the two adjacent arms."""
    order=np.argsort(times,kind="stable")
    pos=np.searchsorted(times[order],budget,side="left")
    if pos<len(order) and times[order[pos]]==budget:
        return np.eye(len(times))[order[pos]]
    if pos in (0,len(order)):
        return None
    lo,hi=order[pos-1:pos+1]
    prob=np.zeros(len(times))
    prob[hi]=(budget-times[lo])/(times[hi]-times[lo])
    prob[lo]=1.-prob[hi]
    assert abs(prob@times-budget)<1.e-8 and (prob>=0).all()
    return prob


def quantile(values,weights,level=.95):
    """Left inverse of the weighted empirical CDF, including repeated values."""
    assert values.shape==weights.shape and (weights>=0).all() and np.isclose(weights.sum(),1.)
    order=np.argsort(values)
    cdf=np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cdf,level-1.e-12)]])


def solve(profit,bounds):
    """Retrospective convex bound, always using a single global draw law."""
    n=len(profit)
    a,b=zip(*bounds,strict=True)
    # HiGHS initializes one process-wide scheduler. Use the same single
    # thread as productmix.upper even when the global bound is solved first.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
        result=linprog(-np.array(profit),A_ub=np.asarray(a),b_ub=np.asarray(b),
                       A_eq=np.ones((1,n)),b_eq=[1.],bounds=(0.,1.),method="highs",
                       options=dict(threads=1))
    if result.status==2:
        return None
    assert result.success,result.message
    prob=np.maximum(result.x,0.)
    prob/=prob.sum()
    assert np.all(np.asarray(a)@prob<=b+np.zeros(len(b))+2.e-7)
    return prob


def mass(items,rate):
    if rate is None:
        return np.ones(len(items))/len(items)
    w=np.zeros(len(items))
    for p in P:
        for y,f in ((0,1.-rate),(1,rate)):
            ok=np.array([r["product"]==p and int(r["positive"])==y for r in items])
            assert ok.sum()>0
            w[ok]=f/(len(P)*ok.sum())
    assert np.isclose(w.sum(),1.)
    return w


def report(weights,grid):
    return "|".join(f"{arm}={a:.10f}" for arm,a in zip(grid,weights,strict=True) if a>1.e-9)


def one(run):
    cfg=read(run)
    arm=cfg["family"]
    keys=sorted(k for k in cfg["arms"] if k not in ADAPTIVE)
    table_data={r["arm"]:r for r in csv.DictReader(parent_file(run,"macro.csv").open())}
    log={k:[] for k in cfg["arms"]}
    for r in csv.DictReader(parent_file(run,"all.csv").open()):
        log[r["arm"]].append(r)
    ids=[r["id"] for r in log[keys[0]]]
    assert len(set(ids))==len(ids)==506 and all([r["id"] for r in rows]==ids for rows in log.values())
    samples={k:np.array([[float(r["forward"]),float(r["reverse"])] for r in rows]).flatten() for k,rows in log.items()}
    draws=np.stack([samples[k] for k in keys])
    v={m:np.array([float(table_data[k][m]) for k in keys]) for m in MEASURES}
    out=[];record=[]
    for rate in SCENARIOS:
        w=np.repeat(mass(log[keys[0]],rate)*.5,2)
        avg=draws@w
        if rate is None:
            np.testing.assert_allclose(avg,[float(table_data[k]["mean_ms"]) for k in keys],atol=1.e-10,rtol=0)
        for target in ADAPTIVE:
            expired()
            sample=samples[target]
            budget=sample@w
            limit=quantile(sample,w)
            exceed=(draws>limit)@w
            gold={m:float(table_data[target][m]) for m in MEASURES}
            base=dict(family=arm,scenario="observed" if rate is None else f"{rate:.2f}",
                      target=target,budget=budget,tail=limit,**{"target_"+k:u for k,u in gold.items()})
            def submit(rule,p):
                d=dict(**base,rule=rule,feasible=int(p is not None))
                if p is not None:
                    z=np.flatnonzero(p>0.)
                    probability=(p[z,None]*w[None,:]).flatten()
                    p95=quantile(draws[z].flatten(),probability)
                    d.update(weights=report(p,keys),mean=avg@p,p95=p95,tail_excess=exceed@p)
                    for k,u in v.items():
                        d[k]=u@p
                        d["delta_"+k]=gold[k]-d[k]
                out.append(d)
                return d
            near=submit("nearest",mixture_nearest(avg,budget))
            assert near["feasible"]
            record.append(dict(family=arm,scenario=near["scenario"],target=target,
                budget=budget,tail=limit,weights=near["weights"],mean=near["mean"],p95=near["p95"],
                **{k:near[k] for k in MEASURES}))
            time=[(avg,budget)]
            false=time+[(v["fp"],gold["fp"])]
            tail=false+[(exceed,.05)]
            for bound,constraints in (("mean",time),("mean_fp",false),("mean_fp_tail",tail)):
                for key in ("micro","joint2048","half2048","capture2048","m14"):
                    submit(bound+"_max_"+key,solve(v[key],constraints))
            for key,benefits in (("binary",("micro","tp")),("location",("micro","joint2048","half2048","capture2048")),
                                ("all",("micro","tp","joint2048","half2048","capture2048"))):
                bounds=tail+[(-v[m],-gold[m]) for m in benefits]
                submit(key+"_dominance",solve(-avg,bounds))
    return out,record


def main():
    jobs=parents()[:4]
    assert set(read(j)["family"] for j in jobs)==set(FAMILIES)
    results=[];near=[]
    for job in jobs:
        a,b=one(job)
        results+=a;near+=b
    panels=[]
    for r in results:
        if r["scenario"] not in ("observed","0.01") or r["target"].startswith("shape25"):
            continue
        if not r["rule"].startswith("mean_fp_tail") and r["rule"]!="nearest" and "dominance" not in r["rule"]:
            continue
        keep=("family","scenario","target","rule","feasible","budget","tail","mean","p95","micro","tp","fp",
              "joint2048","half2048","capture2048","m14","weights")
        panels.append({k:r.get(k,"") for k in keep})
    table("optimistic.csv",results)
    table("nearest.csv",near)
    table("panel.csv",panels)
    dump_metrics([metric("DINO27d","six-dev",r["family"]+"."+r["target"],"equal_time_micro",r["micro"],
        "expected_count","nearest.csv") for r in near if r["scenario"]=="observed"])
    save("summary.json",dict(jobs=jobs,groups=FAMILIES,arms=ADAPTIVE,scenarios=SCENARIOS,
        n=len(results),cohort="Same 506 development samples for all quality columns, irrespective of hypothetical arrival rates.",
        nearest="Uses only measured means. Both branches keep their original training cut. Quality and delay are expectations.",
        upper="Post hoc optimistic mixtures use evaluation outcomes. Tail is weighted inverse CDF. No claim of out-of-sample feasibility.",
        rank="Mixed m14 is branch-conditioned, using the same branch for an item and its reference cutoff. Time is at actual training cut only."))


if __name__=="__main__":
    main()
