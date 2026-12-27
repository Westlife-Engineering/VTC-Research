"""L18. Remove the full branch. Equal-count ranking controls are diagnostic only."""
import numpy as np
from common import PRODUCTS,EXPAND,save
from scorecard import parents,read,table
from evidence.verify import mask_cells,localization
from support.score import bootstrap,compare,changes
from windows.allocation import shuffle
from windows.allocation_score import metrics
from windows.early_score import load,proposals
from vision.analyze import reduce


def equal(signal,active,m):
    out=np.ones(len(signal),dtype=int)
    for sl in (slice(0,16),slice(16,m),slice(m,None)):
        stop=np.sum(active[sl]==0)
        ix=np.argsort(signal[sl],kind="stable")
        out[sl][ix[:stop]]=0
    return out


def main():
    alloc,=parents()
    index=read(read(alloc)["parent"])["index"]
    samples={}; null={}; summaries=[]; checks=[]
    for j,p in enumerate(PRODUCTS+EXPAND):
        old=read(alloc,p+".json")
        _,rows,h,g,x,mask,c=load(index[p])
        m=len(rows)
        cfg=old["config"]
        assert c["ids"]==old["ids"]
        raw=np.array(old["raw"])
        ranked=np.array(old["outside"])
        r=raw[:,0]
        scores=(raw-cfg["offsets"])/cfg["steps"]
        active=np.minimum(1,old["presets"]["spread"]["actions"])
        assert np.array_equal(active,((r>cfg["risk"][1])|(ranked>cfg["outside"])).astype(int))
        idx=np.arange(len(r))
        hits=np.zeros_like(scores,dtype=bool)
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        for key,a in proposals(x,mask,c):
            if key in ("fixed.8","delta.23.mix"):
                t=int(key=="delta.23.mix")
                assert np.array_equal(reduce(a,6),raw[:,t])
                hits[g["pos"],t]=localization(a[g["pos"]],counts,6)["hit"]
        opts=dict(local=np.ones_like(active),dual=active,
                  risk50=(r>cfg["risk"][1]).astype(int),risk25=(r>cfg["risk"][0]).astype(int),
                  out75=(ranked>cfg["outside"]).astype(int),out25=(ranked>np.percentile(ranked[:16],25)).astype(int),
                  equal_risk=equal(r,active,m),equal_out=equal(ranked,active,m))
        for seed in range(512):
            a=shuffle(active,m,5709+j+seed*97)
            if seed==0:
                opts["dual.swap"]=a
                assert np.array_equal(a,np.minimum(1,old["presets"]["spread.swap"]["actions"]))
            values,_=metrics(scores[idx,a],m,g,hits[idx,a])
            acc=null.setdefault(seed,{})
            for k,v in values.items():
                acc[k]=acc.get(k,0)+v/(6 if k in ("auc","roc05") else 1)
        samples[p]={}; predicted={}
        pos,neg=g["pos"],g["neg"]
        def compare_order(z):
            return np.sign(z[pos,None]-z[neg])
        ref=scores[:,1]
        dev=slice(16,m)
        for name,a in opts.items():
            z=scores[idx,a]
            result,s=metrics(z,m,g,hits[idx,a])
            samples[p][name]=s
            predicted[name]=dict(actions=a.tolist(),scores=z.tolist())
            summaries.append(dict(product=p,arm=name,n=m-16,stop=int((a[dev]==0).sum()),**result))
            checks.append(dict(product=p,arm=name,n=m-16,stop=int((a[dev]==0).sum()),stop_neg=int((a[neg]==0).sum()),
                               stop_pos=int((a[pos]==0).sum()),stop_micro=int((a[pos[g["tiny"][pos]]]==0).sum()),
                               changed=int((z[dev]!=ref[dev]).sum()),alerts=int(((z[dev]>0)!=(ref[dev]>0)).sum()),
                               pairs=len(pos)*len(neg),reversal=int((compare_order(z)*compare_order(ref)<0).sum()),
                               ties=int(((compare_order(z)==0)!=(compare_order(ref)==0)).sum())))
        save(p+".json",dict(ids=old["ids"],presets=predicted,config=cfg,raw=old["raw"],outside=old["outside"]))
    names=list(opts)
    total=[]
    for name in names:
        rows=[r for r in summaries if r["arm"]==name]
        assert len(rows)==6
        report={k:sum(r[k] for r in rows)/(6 if k in ("auc","roc05") else 1)
                for k in rows[0] if k not in ("product","arm")}
        total.append(dict(arm=name,**report))
        print(name,report)
    table("all.csv",total)
    table("products.csv",summaries)
    table("checks.csv",checks)
    intervals=[]
    for k in null[0]:
        vals=[r[k] for r in null.values()]
        lo,mid,hi=np.quantile(vals,[.025,.5,.975])
        intervals.append(dict(measure=k,actual=total[1][k],mean=float(np.mean(vals)),
                              lo=float(lo),median=float(mid),hi=float(hi)))
    table("shuffle.csv",intervals)
    save("null.json",[dict(seed=i,**row) for i,row in null.items()])
    comparisons=[]
    for control in ("local","dual"):
        effects={p:{k:compare(x[k],x[control]) for k in names} for p,x in samples.items()}
        ci=bootstrap(effects,names)
        for key in names:
            delta={k:np.concatenate([d[key][k] for d in effects.values()]) for k in samples[PRODUCTS[0]][key]}
            comparisons.append(dict(arm=key,vs=control,**changes(delta),**ci[key]))
    table("paired.csv",comparisons)
    save("summary.json",dict(parent=alloc,rows=total))


if __name__=="__main__":
    main()
