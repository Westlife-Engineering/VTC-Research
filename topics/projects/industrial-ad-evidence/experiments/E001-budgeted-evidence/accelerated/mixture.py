"""T4h. Reweight measured latencies within product, no model or controller selection."""
from collections import defaultdict
import csv
import numpy as np
from accelerated.verify import PRODUCT_ORDER,dev,exclusive
from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table

RATES=(None,0.,.01,.05,.5,1.)
FOCAL="band16_23"
CONTROLS=("b18","b16_18","b12_16_18","b16_23")
LABELS=(FOCAL,*CONTROLS,"cross")


def quantile(x,w):
    """Inverse empirical CDF of individual requests. No interpolation."""
    indices=np.argsort(x.ravel())
    c=np.cumsum(np.repeat(w/2,2)[indices])
    assert abs(c[-1]-1.)<1.e-10
    return x.ravel()[indices[np.searchsorted(c,.95*c[-1]-1e-12)]]


def weights(rows,products,rate):
    active=np.array([r["product"] in products for r in rows])
    target=active/active.sum()
    if rate is None:
        return target
    w=np.zeros(len(rows))
    for p in products:
        hit=np.array([r["product"]==p for r in rows])
        mass=target[hit].sum()
        for flag,value in ((True,rate),(False,1-rate)):
            chosen=hit & np.array([bool(r["label"])==flag for r in rows])
            assert chosen.sum()>0
            w[chosen]=mass*value/chosen.sum()
    assert np.isclose(w.sum(),1.)
    return w


def load(verify):
    meta=read(verify)
    assert meta["fusion"] and meta["n"]==506 and meta["arms"]==18
    rows=[r for p in PRODUCT_ORDER for r in dev(p)]
    assert len(rows)==506 and sum(bool(r["label"]) for r in rows)==275
    source={}
    events=defaultdict(dict)
    for run in meta["runs"]:
        uuid,_=exclusive(run)
        for row in read_jsonl(parent_file(run,"latency.jsonl")):
            if row["mode"] not in ("cached","parallel") or row["phase"]=="warm" or row["label"] not in LABELS:
                continue
            source.setdefault(row["product"],uuid)
            assert source[row["product"]]==uuid
            key=row["mode"],row["label"]
            ix=row["id"],row["phase"]
            assert ix not in events[key]
            events[key][ix]=row
    with parent_file(verify,"all.csv").open() as f:
        observed={(r["mode"],r["label"]):r for r in csv.DictReader(f)}
    data={}
    assert len(events)==2*len(LABELS)
    for k,logs in events.items():
        def get(col):
            return np.array([[logs[r["id"],phase][col] for phase in ("forward","reverse")] for r in rows])
        assert len(logs)==1012
        ms,cpu,called=get("ms"),get("cpu_ms"),get("called")
        assert (called[:,0]==called[:,1]).all()
        assert abs(ms.mean()-float(observed[k]["mean_ms"]))<1.e-10
        assert int(called.sum())==2*int(observed[k]["calls"])
        data[k]=ms,cpu,called[:,0]
    return rows,data,source


def main():
    verify=parents()[0]
    rows,data,source=load(verify)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],bool(r["label"]),bool(r["tiny"])].append(j)
    rng=np.random.default_rng(704)
    ix=np.hstack([rng.choice(g,(4096,len(g))) for g in groups.values()])
    fixed=np.hstack(list(groups.values()))
    scenarios=[]; paired=[]
    for product in ("all",*PRODUCT_ORDER):
        expired()
        ps=PRODUCT_ORDER if product=="all" else (product,)
        for rate in RATES:
            w=weights(rows,ps,rate)
            tag=dict(product=product,abnormal="observed" if rate is None else rate,
                     positive_weight_items=int((w>0).sum()))
            for (mode,k),(ms,cpu,calls) in data.items():
                mean=w@ms
                scenarios.append(dict(**tag,mode=mode,label=k,mean_ms=mean.mean(),p95_ms=quantile(ms,w),
                    cpu_ms=w@cpu.mean(1),call_prob=w@calls,forward=mean[0],reverse=mean[1]))
                if k not in CONTROLS:
                    continue
                band=data[mode,FOCAL][0]
                delta=band-ms
                gap=w@delta
                pair=dict(**tag,mode=mode,base=k,label=FOCAL,delta=gap.mean(),forward=gap[0],reverse=gap[1],
                          p95_gap=quantile(band,w)-quantile(ms,w),lo="",hi="",min_lopo="",max_lopo="")
                if product=="all":
                    # Resampling within product / label / tiny keeps each observation's design weight fixed.
                    boot=(delta.mean(1)[ix]*w[fixed]).sum(1)
                    lo,hi=np.percentile(boot,[2.5,97.5])
                    lopo=[weights(rows,[q for q in ps if q!=p],rate)@delta.mean(1) for p in ps]
                    pair.update(lo=lo,hi=hi,min_lopo=min(lopo),max_lopo=max(lopo))
                paired.append(pair)
    table("scenarios.csv",scenarios)
    table("paired.csv",paired)
    save("summary.json",dict(source=verify,products=source,n=len(rows),scenarios=len(scenarios),pairs=len(paired),
                              quantile="weighted empirical inverse CDF, both directions",rates=RATES))


if __name__=="__main__":
    main()
