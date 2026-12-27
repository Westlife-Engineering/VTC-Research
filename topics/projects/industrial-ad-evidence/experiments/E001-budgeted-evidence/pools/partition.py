"""W14. Within-product training control repartition. No P0 pooling."""
import csv
from math import comb
import numpy as np
from common import EXPAND,OUT,expired,parent_file,save,sha
from decision.sequence import decisions,reference
from pools.replay import ARMS4,SPECS,control,source
from scorecard import dump_metrics,metric,parents,read,table

REPS=4096
ARMS=ARMS4+("full12_20","full16_23","only12","only16","only20")
FIELDS=("micro","tp","fp","m14","blocks","reads","late")
CELLS=("TT","TF","FT","FF")


def split(p):
    seed=int(sha(("W14/42/"+p).encode())[:16],16)
    rng=np.random.default_rng(seed)
    keys=rng.random((REPS,32))
    idx=np.vstack([np.arange(32),keys.argsort(axis=1)])
    return np.sort(idx.reshape(-1,2,16),axis=2)


def simulate(raw,groups,parts):
    pos,neg=groups["pos"],groups["neg"]
    tiny=pos[groups["tiny"][pos]]
    assert np.array_equal(np.sort(np.r_[pos,neg]),np.arange(16,len(raw[8])-16))
    dev=slice(16,-16)
    n=len(neg)
    lut=np.array([comb(k,14)/comb(n,14) for k in range(n+1)])
    series=np.empty((len(parts),len(ARMS),4,len(FIELDS)),dtype=float)
    both=np.r_[np.arange(16),np.arange(len(raw[8])-16,len(raw[8]))]
    for start in range(0,len(parts),256):
        expired()
        batch=slice(start,start+256)
        idx=both[parts[batch]]
        for norm in range(2):
            z={}
            for d,y in raw.items():
                fit=y[idx[:,norm]]
                mu=fit.mean(1,keepdims=True)
                sd=fit.std(1,keepdims=True)
                assert np.min(sd)>1e-8
                z[d]=(y[None]-mu)/sd
            for k,arm in enumerate(ARMS):
                pair,steps=SPECS[arm]
                score=reference(z,pair,steps)
                win=(score[:,tiny,None]>score[:,None,neg]).sum(2)
                m14=lut[win].mean(1)
                for take in range(2):
                    threshold=np.take_along_axis(score,idx[:,take],1).max(1,keepdims=True)
                    alarm,depth,reads=decisions(z,threshold,pair,steps)
                    assert np.array_equal(alarm,score>threshold)
                    series[batch,k,2*norm+take]=np.stack([alarm[:,tiny].sum(1),alarm[:,pos].sum(1),
                            alarm[:,neg].sum(1),m14,depth[:,dev].sum(1),reads[:,dev].sum(1),
                            (depth[:,dev]==pair[1]).sum(1)],axis=1)
    assert np.isfinite(series).all()
    return series


def stats(row,x):
    v=x[1:]
    low,mid,hi=np.quantile(v,[.05,.50,.95])
    return dict(**row,observed=x[0],mean=v.mean(),p05=low,p50=mid,p95=hi,
                positive=(v>1e-12).mean(),negative=(v< -1e-12).mean(),
                abs_at_least=(np.abs(v)>=abs(x[0])-1.e-12).mean())


def summarize(label,series,n):
    out=[];trade=[]
    for i,arm in enumerate(ARMS):
        states=series[:,i]
        base=series[:,ARMS.index(control(arm))]
        a,b,c,d=states.transpose(1,0,2)
        variants=dict(AA=a,BB=d,BB_minus_AA=d-a,scale=.5*(c-a+d-b),threshold=.5*(b-a+d-c),
                      interaction=d-c-b+a)
        if arm in ARMS4:
            baseline=base[:,0]
            variants.update(vs_unbounded=a-baseline)
            if arm=="tri12":
                variants["vs_clip12"]=a-series[:,ARMS.index("clip12_100"),0]
            for method,value in variants.items():
                if not method.startswith("vs_"):
                    continue
                micro=value[1:,FIELDS.index("micro")]
                fp=value[1:,FIELDS.index("fp")]
                diff=value[1:,FIELDS.index("m14")]
                trade.append(dict(group=label,arm=arm,comparison=method,
                                  more_micro_no_more_fp=np.mean((micro>0)&(fp<=0)),
                                  less_micro_no_less_fp=np.mean((micro<0)&(fp>=0)),
                                  same_counts=np.mean((micro==0)&(fp==0)),
                                  positive_m14_more_micro=np.mean((diff>1.e-12)&(micro>0)),
                                  positive_m14_no_more_micro=np.mean((diff>1.e-12)&(micro<=0))))
        for kind,val in variants.items():
            for k,field in enumerate(FIELDS):
                if field in ("blocks","reads"):
                    value=val[:,k]/n
                    field+="_mean"
                else:
                    value=val[:,k]
                out.append(stats(dict(group=label,arm=arm,comparison=kind,metric=field),value))
    return out,trade


def main():
    w13,w12,w11=parents()
    assert read(w13)["w12"]==w12 and read(w12)["w11"]==w11
    with parent_file(w12,"w12-product.csv").open() as f:
        base={(r["product"],r["arm"],r["cell"]):r for r in csv.DictReader(f)}
    out=[];trade=[];all_data=[];indices=[]
    checked=0
    for p in EXPAND:
        rows,g,raw,index,_=source(w11,p)
        idx=split(p)
        series=simulate(raw,g,idx)
        for i,arm in enumerate(ARMS):
            for j,c in enumerate(CELLS):
                prior=base[p,arm,c]
                for k,field in enumerate(FIELDS):
                    assert abs(series[0,i,j,k]-float(prior[field]))<1.e-12
                    checked+=1
        a,b=summarize(p,series,len(rows)-16)
        all_data.append(series)
        indices.append(idx)
        out.extend(a);trade.extend(b)
        print(p,"done")
    total=np.stack(all_data).sum(0)
    total[...,FIELDS.index("m14")]/=len(EXPAND)
    a,b=summarize("P1",total,420)
    out.extend(a);trade.extend(b)
    np.savez_compressed(OUT/"partitions.npz",idx=np.stack(indices),results=np.stack(all_data))
    table("w14-table.csv",out)
    table("w14-trade.csv",trade)
    dump_metrics([metric("W14","P1",q["arm"],"positive_m14",q["positive"],"fraction","w14-table.csv")
                  for q in a if q["comparison"]=="vs_unbounded" and q["metric"]=="m14"])
    save("summary.json",dict(w13=w13,w12=w12,w11=w11,n=420,products=EXPAND,reps=REPS,
                             arms=ARMS,fields=FIELDS,cells=CELLS,checks=checked,
                             first="observed partition at index 0, all summaries except observed exclude it",
                             design="P1 within 32 approved training normals only. No P0. Sensitivity, not independent validation."))


if __name__=="__main__":
    main()
