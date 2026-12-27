"""P21. Exact low decisions under partial normal memory reads.

For each guard reduce partial per-subpatch normal minima on the SAME affine
scale as the complete bank. This upper bound can force an early negative.
All other decisions still use the full bank. No offline reordering by labels.
"""
from itertools import combinations,product
import numpy as np
from common import expired,save
from retrieval.score import load,MODELS,P
from decision.sequence import ARMS,reference,decisions
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

KEYS=("clip12_100","tri12","clip16_50","quad","four_wide")
SCHEDULES=((1,2,4,8),(1,8),(2,8),(4,8),(6,8))
ORDERS=("uniform","first","last","fit")
STEPS=tuple(sorted(set(k for s in SCHEDULES for k in s)))
CHOICES={k:np.array(list(combinations(range(8),k))) for k in STEPS}


def build(d):
    # d = N,196,4,8 already minimized within a reference.
    assert d.ndim==4 and d.shape[1:]==(196,4,8)
    base=reduce(d.min(-1).max(-1),2)
    center,scale=base[:16].mean(),base[:16].std()
    assert scale>1.e-8
    trans=lambda value:(value-center)/scale
    z=trans(base)
    prefix={}
    for k in STEPS:
        x=[]
        for subset in CHOICES[k]:
            val=d[...,subset[0]]
            for j in subset[1:]:
                val=np.minimum(val,d[...,j])
            x.append(reduce(val.max(-1),2))
        prefix[k]=trans(np.stack(x))
        assert np.all(prefix[k]>=z)
    # Fit-only order: greedily reduce mean score of the 16 training normals.
    chosen=set();greedy=[]
    for i in range(8):
        def value(j):
            a=sorted(chosen|{j})
            u=d[:16,:,:,a].min(-1).max(-1)
            return reduce(u,2).mean()
        best=min((value(j),j) for j in range(8) if j not in chosen)[1]
        chosen.add(best);greedy.append(best)
    indexes={k:np.flatnonzero(np.all(CHOICES[k]==sorted(greedy[:k]),axis=1)).item() for k in STEPS}
    return z,prefix,greedy,indexes


def cumulative(bounds,idx):
    cert={}
    for order in ORDERS:
        bysize={}
        for k,v in bounds.items():
            if order=="uniform":
                bysize[k]=v.mean(0)
            else:
                row={"first":0,"last":-1,"fit":idx[k]}[order]
                bysize[k]=v[row].astype(float)
        for k,l in zip(STEPS,STEPS[1:]):
            assert np.all(bysize[k]<=bysize[l]+1.e-10)
        for steps in SCHEDULES:
            n=np.full(bysize[8].shape,float(steps[0]))
            batches=np.ones_like(n)
            for k,l in zip(steps,steps[1:]):
                n+=(l-k)*(1-bysize[k])
                batches+=1-bysize[k]
            yield order,steps,n,batches,bysize[steps[-2]]


def main():
    p20,u22=parents()[:2]
    index=read(p20)["index"]
    parts=[];bydepth=[]
    for p in P:
        saved=read(u22,p+".json")
        detail={}
        for m in MODELS:
            expired()
            name,tower,rows,h,g,a,cfg=load(index[m][p])
            assert (name,tower)==(p,m) and saved["ids"]==[r["id"] for r in rows+h]
            n=len(rows);dev=np.arange(16,n);neg=g["neg"]
            sub={k:build(np.array(a[:n,k-1])) for k in (8,12,16,20,23)}
            z={k:v[0] for k,v in sub.items()}
            detail[m]=dict(greedy={k:v[2] for k,v in sub.items()},arms={})
            for arm in KEYS:
                pair,guards=ARMS[arm]
                old=saved["plans"][m][arm]
                ref=reference(z,pair,guards)
                assert ref.tolist()==old["scores"][:n]
                t=old["cut"]
                pred,depth,reads=decisions(z,t,pair,guards)
                assert np.array_equal(pred,ref>t) and depth.tolist()==old["depth"][:n]
                sums={}
                for j,r in (*guards,(pair[1],None)):
                    expired()
                    reached=depth>=j
                    _,prefix,_,idx=sub[j]
                    if r is not None:
                        cert={k:x+r<=t for k,x in prefix.items()}
                    else:
                        cert={k:.5*(x+z[pair[0]])<=t for k,x in prefix.items()}
                    assert np.array_equal(cert[8][0]&reached,~pred&(depth==j))
                    for k,u in cert.items():
                        assert not np.any(u&reached&(~cert[8][0]|pred))
                        bydepth.append(dict(product=p,model=m,arm=arm,depth=j,k=k,subsets=len(u),
                                reached=int(reached[dev].sum()),low=int((reached&cert[8][0])[dev].sum()),
                                avg=(u.mean(0)*reached)[dev].sum(),first=int((u[0]&reached)[dev].sum()),
                                best=int((u.any(0)&reached)[dev].sum()),greedy=int((u[idx[k]]&reached)[dev].sum())))
                    for order,sched,refs,sync,early in cumulative(cert,idx):
                        key=(order,"-".join(map(str,sched)))
                        if key not in sums:
                            sums[key]=np.zeros((3,n))
                        sums[key]+=np.stack([refs,sync,early])*reached
                detail[m]["arms"][arm]={}
                for (order,sched),(refs,sync,early) in sums.items():
                    assert np.all(refs<=8*reads+1.e-10) and np.all(sync>=reads)
                    assert np.all(early<=~pred)
                    parts.append(dict(product=p,model=m,arm=arm,order=order,schedule=sched,
                        items=len(dev),normal=len(neg),full=8*reads[dev].sum(),reduced=refs[dev].sum(),
                        calls=reads[dev].sum(),batches=sync[dev].sum(),saved_early=early[dev].sum(),
                        full_neg=8*reads[neg].sum(),reduced_neg=refs[neg].sum(),fp=int(pred[neg].sum())))
                    detail[m]["arms"][arm][order+"."+sched]=dict(refs=refs[dev].tolist(),
                              calls=sync[dev].tolist(),saved_early=early[dev].tolist())
        save(p+".json",dict(ids=saved["ids"][16:n],detail=detail))
    total=[];metrics=[]
    for m,arm,order,steps in product(MODELS,KEYS,ORDERS,SCHEDULES):
        schedule="-".join(map(str,steps))
        d=dict(model=m,arm=arm,order=order,schedule=schedule)
        s=[r for r in parts if all(r[k]==v for k,v in d.items())]
        assert [r["product"] for r in s]==list(P)
        d.update({k:sum(r[k] for r in s) for k in s[0] if k not in d and k!="product"})
        assert (d["items"],d["normal"])==(506,231)
        d.update(ref_fraction=d["reduced"]/d["full"],normal_fraction=d["reduced_neg"]/d["full_neg"],
            batch_increment=(d["batches"]-d["calls"])/d["items"])
        total.append(d)
        if order=="uniform":
            metrics.append(metric("P21","six-dev",f"{m}.{arm}.{schedule}","ref_fraction",d["ref_fraction"],"fraction","macro.csv"))
            if m=="7B":
                print(arm,schedule,*(round(d[k],3) for k in ("ref_fraction","normal_fraction","batch_increment","saved_early")))
    table("product.csv",parts)
    table("macro.csv",total)
    table("stage.csv",bydepth)
    dump_metrics(metrics)
    save("summary.json",dict(source=p20,u22=u22,n=506,keys=KEYS,orders=ORDERS,schedules=SCHEDULES,
        uniform="Exact mean over uniform random permutations of the 8 references by marginal subset probabilities.",
        fit="Per depth greedily minimize mean upper bound on trainfit. No development items.",
        saved_early="Decided low without full retrieval. Other rows preserve the original layer decision.",
        units="Each read counts one reference for all query cells. Batches sum logical rounds, no timing claim."))


if __name__=="__main__":
    main()
