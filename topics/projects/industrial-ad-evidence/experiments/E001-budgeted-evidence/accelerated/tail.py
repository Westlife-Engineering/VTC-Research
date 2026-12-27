"""T4n. Single service times, fixed score rules, held product masses and two passes per item."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table
from accelerated.binary import ARMS
from accelerated.binary_check import align
from accelerated.mixture import quantile,weights
from accelerated.verify import PRODUCT_ORDER,dev,exclusive

WEIGHT=("all_items","normal_items","equal_products")
RATES=(0.,.01,.05,.5,1.)
DYNAMIC=[k for k,a in ARMS.items() if a.kind=="need"]


def distribution(rows,rule,rate):
    if rule=="observed":
        assert rate is None
        return np.ones(len(rows))/len(rows)
    hit=np.array([[r["product"]==p for r in rows] for p in PRODUCT_ORDER])
    pos=np.array([bool(r["label"]) for r in rows])
    if rule=="all_items":
        mass=hit.sum(1)/len(rows)
    elif rule=="normal_items":
        mass=hit[:,~pos].sum(1)/(~pos).sum()
    else:
        assert rule=="equal_products"
        mass=np.full(len(PRODUCT_ORDER),1./len(PRODUCT_ORDER))
    w=np.zeros(len(rows))
    for value,group in zip(mass,hit,strict=True):
        for tag,prob in ((pos,rate),(~pos,1-rate)):
            sel=tag&group
            w[sel]=value*prob/sel.sum()
    assert np.isclose(w.sum(),1) and np.isclose(w[pos].sum(),rate)
    if rule=="all_items":
        np.testing.assert_allclose(w,weights(rows,PRODUCT_ORDER,rate))
    return w


def bootstrap(rows):
    rng=np.random.default_rng(704)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    ix=np.hstack([rng.choice(v,(4096,len(v))) for v in groups.values()])
    return np.stack([np.bincount(v,minlength=len(rows)) for v in ix])


def percentile_repeats(x,mass):
    values=x.ravel()
    idx=np.argsort(values)
    cumulative=np.cumsum(mass[:,idx//2]*.5,axis=1)
    assert np.allclose(cumulative[:,-1],1.)
    return values[idx[np.argmax(cumulative>=.95-1.e-12,axis=1)]]


def intervals(v):
    a,b=np.percentile(v,[2.5,97.5])
    return a,b


def describe(k,w,x,cpu,late):
    p95=quantile(x,w)
    tail=w[:,None]*.5*(x>p95)
    fraction=tail.sum()
    assert 0<fraction<.0500001
    return dict(arm=k,mean_ms=w@x.mean(1),p95_ms=p95,forward=w@x[:,0],reverse=w@x[:,1],
                cpu_ms=w@cpu.mean(1),late=w@late,above_p95=fraction,late_given_above=(tail.T@late).sum()/fraction)


def main():
    verified=parents()[0]
    m=read(verified)
    assert m["calls"]==23584 and m["arms"]==22 and m["n"]==506
    source=m["run"]
    exclusive(source)
    rows=[r for p in PRODUCT_ORDER for r in dev(p)]
    logs=read_jsonl(parent_file(source,"latency.jsonl"))
    times,cpu,second,_,_=align(rows,logs)
    with parent_file(verified,"all.csv").open() as f:
        checks={r["arm"]:r for r in csv.DictReader(f)}
    keys=[k for k,a in ARMS.items() if a.kind!="shuffle"]
    for k in keys:
        assert times[k].shape==(1012//2,2) and abs(float(checks[k]["mean_ms"])-times[k].mean())<1.e-10
        assert int(checks[k]["second"])==second[k].sum()
    pos=np.array([bool(r["label"]) for r in rows])
    assert pos.sum()==275
    occurs=bootstrap(rows)
    conditional=[]; endpoint=[]; paired=[]; scenarios=[]
    modes=["observed",*WEIGHT]
    seen={}
    for p in PRODUCT_ORDER:
        hit=np.array([r["product"]==p for r in rows])
        for y in (False,True):
            sub=hit&(pos==y)
            for k in keys:
                conditional.append(dict(product=p,label=int(y),n=sub.sum(),second=second[k][sub].sum(),
                                        **describe(k,sub/sub.sum(),times[k],cpu[k],second[k])))
    for rule in modes:
        expired()
        settings=(None,) if rule=="observed" else RATES
        for rate in settings:
            w=distribution(rows,rule,rate)
            for k in keys:
                d=describe(k,w,times[k],cpu[k],second[k])
                scenarios.append(dict(weight=rule,rate=rate if rate is not None else pos.mean(),**d))
                seen[rule,rate,k]=d
        if rule=="observed":
            continue
        w=distribution(rows,rule,.01)
        mass=occurs*w
        assert np.allclose(mass.sum(1),1.)
        means={}; tails={}
        for k in keys:
            expired()
            means[k]=mass@times[k].mean(1)
            tails[k]=percentile_repeats(times[k],mass)
            assert quantile(times[k],w)==percentile_repeats(times[k],w[None,:])[0]
        for k in DYNAMIC:
            label,_,_=k.split(".")
            q0=seen[rule,0.,k]["late"]
            q1=seen[rule,1.,k]["late"]
            crossing=(.05-q0)/(q1-q0) if q0!=q1 else None
            q=mass@second[k]
            lo,hi=intervals(q)
            below=(q<=.05+1.e-12)
            plo,phi=intervals(tails[k])
            episode=seen[rule,.01,k]
            assert np.isclose(.99*q0+.01*q1,episode["late"])
            endpoint.append(dict(weight=rule,arm=k,normal=q0,positive=q1,
                                 crossing_rate=crossing if crossing is not None and 0<=crossing<=1 else "",
                                 one_pct=episode["late"],lo=lo,hi=hi,share_at_most_5pct=below.mean(),
                                 p95=episode["p95_ms"],lo95=plo,hi95=phi,
                                 p95_med_if_low=np.median(tails[k][below]) if below.any() else "",
                                 p95_med_if_high=np.median(tails[k][~below]) if (~below).any() else ""))
            for base in (k.replace(".need",".all"),"band"+label,"b12","b16","b18","b12_16","b16_18","b12_16_18"):
                lo,hi=intervals(means[k]-means[base])
                l95,h95=intervals(tails[k]-tails[base])
                cmp=seen[rule,.01,base]
                paired.append(dict(weight=rule,rate=.01,arm=k,base=base,delta=episode["mean_ms"]-cmp["mean_ms"],
                                   lo=lo,hi=hi,p95=episode["p95_ms"]-cmp["p95_ms"],lo95=l95,hi95=h95))
    table("conditional.csv",conditional)
    table("scenarios.csv",scenarios)
    table("boundary.csv",endpoint)
    table("paired.csv",paired)
    save("summary.json",dict(source=source,verified=verified,n=len(rows),arms=keys,replicates=len(occurs),seed=704,
                             rates=RATES,product_weights=WEIGHT,tail="inverse empirical CDF, both calls; strict exceedance"))


if __name__=="__main__":
    main()
