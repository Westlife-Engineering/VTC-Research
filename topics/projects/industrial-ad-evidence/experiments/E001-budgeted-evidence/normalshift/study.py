"""DINO6b. Fixed-score source screening with W04 controls and exact conditional maxima."""
from math import comb
import numpy as np
from common import expired,save
from evidence.verify import groups
from normalshift.exchange import NAMES,PAIRS,LABELS,diagnose,adjust,exact_counts,NMC
from normalshift.original import SIZES
from scorecard import parents,read,table,metric,dump_metrics
from stability.repeat import P,PRODUCTS,original
from stability.repeat_score import trio
from stability.shift import probability
from vision.analyze import reduce

SEED=61439


def data(p,info,w04):
    rows,h,g,refs=groups(p)
    fit=original(p)
    extra=info["index"][p]
    assert extra["fit"]==[r["id"] for r in fit] and extra["refs"]==[r["id"] for r in refs]
    source=read(info["curves"],p+".json")
    assert source["ids"]==[r["id"] for r in rows+h] and g["nfit"]==16
    x=[np.array(source["scores"][f"{k}.half.b12.global.cell2"])[:len(rows)] for k in SIZES]
    y=[extra["scores"][str(k)] for k in SIZES]
    for k,top in ((392,2),(672,6)):
        prev,current,old=trio(w04,"7B",p,k)
        assert all(np.array_equal(g[f],old[f]) for f in g)
        x.append(reduce(current,top))
        y.append(reduce(prev,top))
    x=np.stack(x,1)
    f=np.stack(y,1)
    assert np.isfinite(x).all() and np.isfinite(f).all()
    return dict(T=x[:16],F=f,D=x[g["neg"]]),x[g["pos"][g["tiny"][g["pos"]]]]


def deleted(z,v):
    n=len(v)
    assert n>=15
    beats=z[:,None]>v
    p=np.array([comb(k,14)/comb(n-1,14) for k in range(n)])
    return p[beats.sum(1)[:,None]-beats].mean(0)


def screen(p,pools,tiny,outputs,edges,delone):
    q=pools["D"]
    for source,ref in pools.items():
        values=[]
        for i,arm in enumerate(NAMES):
            u=ref[:,i];v=tiny[:,i];w=q[:,i]
            m=probability(v,u)
            z=probability(w,u,same=source=="D")
            omit=deleted(v,u)
            assert abs(m.mean()-omit.mean())<1.e-10
            row=dict(product=p,arm=arm,source=source,n=len(u),n_neg=len(q),n_tiny=len(v),
                     m14=m.mean(),e_micro=m.sum(),e_fp=z.sum(),leave_min=omit.min(),leave_max=omit.max())
            if source!="D":
                false=w>u.max();hit=v>u.max()
                cut=np.sort(u)[-2]
                row.update(micro=hit.sum(),fp=false.sum(),cut=u.max(),top=int(u.argmax()),
                           drop_gain=(v>cut).sum()-hit.sum(),drop_fp=(w>cut).sum()-false.sum())
            outputs.append(row)
            values.append((m,omit))
        for i,j in PAIRS:
            a,da=values[i];b,db=values[j]
            diff=b-a;drops=db-da
            r=dict(product=p,arm=NAMES[j]+"-"+NAMES[i],source=source,
                   m14=diff.mean(),micro_expected=diff.sum(),low=drops.min(),high=drops.max(),
                   fp_expected=outputs[j-5]["e_fp"]-outputs[i-5]["e_fp"])
            if source!="D":
                aa=tiny[:,i]>ref[:,i].max();bb=tiny[:,j]>ref[:,j].max()
                fa=q[:,i]>ref[:,i].max();fb=q[:,j]>ref[:,j].max()
                r.update(rescue=(bb&~aa).sum(),loss=(aa&~bb).sum(),fp_up=(fb&~fa).sum(),fp_down=(fa&~fb).sum())
            edges.append(r)
            for k,v in enumerate(drops):
                delone.append(dict(product=p,arm=r["arm"],source=source,idx=k,delta=v,change=v-diff.mean()))


def summarize(records,mean,count):
    result=[]
    for source in ("D","T","F"):
        for arm in dict.fromkeys(r["arm"] for r in records):
            for cohort,labels in (("six",P),("initial",PRODUCTS),("expand",P[len(PRODUCTS):])):
                sel=[r for r in records if r["arm"]==arm and r["source"]==source and r["product"] in labels]
                assert len(sel)==len(labels)
                v={k:np.mean([r[k] for r in sel]) for k in mean}
                v.update({k:np.sum([r[k] for r in sel]) for k in count if k in sel[0]})
                result.append(dict(arm=arm,source=source,cohort=cohort,**v))
    return result


def main():
    n6a,w04,curve=parents()[:3]
    info=read(n6a)
    assert info["curves"]==curve
    rng=np.random.default_rng(SEED)
    records=[];diffs=[];deleted_rows=[];rank=[];tails=[];runs=[]
    for p in P:
        expired()
        pools,tiny=data(p,info,w04)
        screen(p,pools,tiny,records,diffs,deleted_rows)
        main,aux,placebo=("TD","TF","FD") if p in PRODUCTS else ("TD","FD","TF")
        for phase,(a,b) in zip(("main","repeat","same"),(main,aux,placebo),strict=True):
            sim=diagnose(p,phase,a,b,pools[a],pools[b],tails,rank,rng)
            if phase=="main":
                runs.append(sim)
        print(p,len(tiny),len(pools["D"]),flush=True)
    aggregate=adjust(runs)
    detail=exact_counts(tails)
    for x in aggregate:
        print(x["arm"],x["centered"],x["p_max9"])
    macro=summarize(records,["m14"],"n_neg n_tiny e_micro e_fp micro fp drop_gain drop_fp".split())
    pair=summarize(diffs,["m14","low","high"],"micro_expected fp_expected rescue loss fp_up fp_down".split())
    for name,rows in (("macro",macro),("pair",pair),("data",records),("deltas",diffs),("deleted",deleted_rows),
            ("ranks",rank),("tails",tails),("tests",aggregate),("joint",detail)):
        table(name+".csv",rows)
    metrics=[]
    for r in macro:
        if r["cohort"]=="six":
            metrics.append(metric("DINO6b","six-dev",r["arm"]+"-"+r["source"],"m14",r["m14"],"fraction","macro.csv"))
    dump_metrics(metrics)
    save("summary.json",dict(n=506,original=n6a,source=curve,other=w04,methods=NAMES,
        seed=SEED,draws=NMC,hypotheses=LABELS,
        rank="Centered P(right > left) + 0.5*ties - 0.5, differences of centered ranks for arm pairs.",
        sources="T=trainfit, D=dev normal, F=original fit (test in initial, train in expanded).",
        null="Jointly exchange source indicators within product, fixed 16 in left group."))


if __name__=="__main__":
    main()
