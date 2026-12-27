"""X05a. What survives folding a static normal prior into the projection?"""
import csv
from itertools import product
import numpy as np
from common import expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce
from xcontext.fold import OPTIONS,TAPS,LABELS,load


def main():
    index={read(r)["product"]:r for r in parents()[:6]}
    assert set(index)==set(P)
    by=[];deltas=[];checks=[]
    for p in P:
        expired()
        run=index[p]
        cfg=read(run,"design.json")
        name,rows,h,g,old,_,ctrl=load(cfg["sources"][p])
        assert name==p and cfg["ids"]==[r["id"] for r in rows+h]
        assert cfg["arms"]==list(OPTIONS) and cfg["taps"]==list(TAPS)
        logs=csv.DictReader(parent_file(run,"checks.csv").open())
        a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
        assert a.shape==(len(rows+h),len(OPTIONS),len(TAPS),196) and np.isfinite(a).all()
        assert np.array_equal(a[:,0],old[:,0]) and np.all((a==-10000)==(old[:,0:1,0:1]==-10000))
        for x,r,info in zip(a,rows+h,logs,strict=True):
            assert r["id"]==info["id"] and sha(x.tobytes())==info["sha"]
        counts=mask_cells([rows[i] for i in g["pos"]],14)
        dev=np.arange(16,len(rows))
        scores={}
        for ti,j in enumerate(TAPS):
            parts={}
            cases=dict(zip(OPTIONS,a[:,:,ti].swapaxes(0,1),strict=True))
            for k,orig in (("split","head_fit_both"),("split_mask","none_both")):
                cases[k]=old[:,LABELS.index(orig),ti]
            active=cases["cache"]>=-1
            for mode,mat in cases.items():
                arm=f"{mode}.b{j}"
                z=reduce(mat,2)
                scores[arm]=z.tolist()
                d,obs=record(p,392,rows,g,counts,mat,arm,2,mode=mode,depth=j)
                d["to_full"]=np.abs(mat[dev]-ctrl["full",j][dev])[active[dev]].mean()
                d["to_cache"]=np.abs(mat[dev]-cases["cache"][dev])[active[dev]].mean()
                d["max_cache"]=np.abs(mat-cases["cache"]).max()
                parts[mode]=d,obs
                by.append(d)
            for base in ("cache","mask","own"):
                for mode in cases:
                    if mode!=base:
                        deltas.append(dict(product=p,source=base,mode=mode,depth=j,**effect(parts[base],parts[mode])))
            for k,l in (("own","direct"),("own","split"),("mask","split_mask")):
                x,y=[reduce(cases[z],2) for z in (k,l)]
                checks.append(dict(product=p,left=k,right=l,depth=j,
                     max_abs=np.abs(x-y).max(),mae=np.abs(x[dev]-y[dev]).mean(),
                     flip=int(((x[dev]>max(x[:16]))!=(y[dev]>max(y[:16]))).sum())))
        save(p+".json",dict(ids=cfg["ids"],scores=scores))
    summary=[];diffs=[];metrics=[]
    for j,k in product(TAPS,cases):
        v=[r for r in by if (r["depth"],r["mode"])==(j,k)]
        d=macro(v,"arm depth mode".split())
        d.update(to_full=np.mean([r["to_full"] for r in v]),to_cache=np.mean([r["to_cache"] for r in v]),
                 max_cache=np.max([r["max_cache"] for r in v]))
        summary.append(d)
        metrics.append(metric("X05a","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
        if j==23:
            print(k,*(round(d[f],5) for f in "m14 tiny_roc05 micro fp win tiny_hit to_full".split()))
        for source in ("cache","mask","own"):
            if k!=source:
                v=[r for r in deltas if (r["depth"],r["mode"],r["source"])==(j,k,source)]
                diffs.append(pooled(v,["depth","mode","source"]))
    for name,r in (("macro",summary),("effects",diffs),("checks",checks),("product",by),("paired",deltas)):
        table(name+".csv",r)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,n=506,taps=TAPS,arms=tuple(cases),
        float_error=max(read(r)["float_error"] for r in index.values()),
        direct="SDPA for live tokens. Explicit scale and offset then cast back to half.",
        split="FP32 two-way softmax intervention in X05. Fixed head mass and conditional background across trainfit.",
        own="Folded learned scale and offset from the same product's 16 normal training images.",
        transfer="Other five training products, still using this product's reference bank and independent fit cutoff."))


if __name__=="__main__":
    main()
