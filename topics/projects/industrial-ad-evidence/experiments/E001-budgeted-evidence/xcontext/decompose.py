"""X05. Per-query attention moments, downstream drift and paired effects.

Only the inference pass on trainfit may supply fixed attention moments.
All mask and visibility metadata are introduced here, after inference.
"""
import csv
from itertools import product
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce
from xcontext.attention import LABELS,MODES,LAYERS,TAPS
from xcontext.score import load as origin

FIELDS=("mass","mass_sd","mass_abs_change","content_rmse","output_rmse","output_rms")
BASE=("native_both","split_both","none_both")


def load(run):
    cfg=read(run,"design.json")
    p,rows,h,g,old,_,ctrl=origin(cfg["x01"])
    assert p==cfg["product"] and cfg["ids"]==[r["id"] for r in rows+h]
    assert cfg["labels"]==list(LABELS) and cfg["taps"]==list(TAPS) and cfg["layers"]==list(LAYERS)
    a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    b=np.load(parent_file(run,"statistics.npy"),allow_pickle=False)
    checks=csv.DictReader(parent_file(run,"checks.csv").open())
    assert a.shape==(len(rows+h),len(LABELS),len(TAPS),196)
    assert b.shape==(len(rows+h),len(LABELS)-1,2,16,len(FIELDS))
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.all(b>=0) and np.all(b[...,0]<=1)
    assert np.all(b[:,0,:,:,2:5]==0) and np.array_equal(a[:,0],old[:,0])
    assert np.all((a==-10000.)==(old[:,0:1,0:1]==-10000.))
    for r,x,y,c in zip(rows+h,a,b,checks,strict=True):
        assert r["id"]==c["id"] and sha(x.tobytes())==c["sha"] and sha(y.tobytes())==c["mass"]
    for i,(arm,stage) in enumerate(MODES):
        if stage=="16":
            assert np.array_equal(a[:,i,:2],a[:,1,:2]) and np.array_equal(b[:,i-1,0],b[:,0,0])
        if stage=="8":
            assert np.all(b[:,i-1,1,:,2:5]==0)
        if arm.endswith("_content"):
            assert np.all(b[:,i-1,:,:,2]==0)
        if arm.endswith("_mass"):
            assert np.all(b[:,i-1,:,:,3]==0)
    return p,rows,h,g,a,b.astype(float),ctrl


def head_stats(p,s,dev,g):
    vals=[]
    for k,name in enumerate(LABELS[1:]):
        for j,l in enumerate(LAYERS):
            for pop,ix in (("dev",dev),("normal",g["neg"]),("tiny",g["pos"][g["tiny"][g["pos"]]])):
                z=s[ix,k,j]
                v=dict(zip(FIELDS,z.mean(axis=(0,1)),strict=True))
                v.update(rel_rms=np.sqrt((z[...,4]**2).sum()/(z[...,5]**2).sum()),
                         min_head=z[...,0].mean(0).min(),max_head=z[...,0].mean(0).max(),
                         mass_q90=np.percentile(z[...,0],90),mass_q10=np.percentile(z[...,0],10))
                vals.append(dict(product=p,arm=name,block=l+1,pop=pop,**v))
    return vals


def main():
    index={read(r)["product"]:r for r in parents()[:6]}
    assert len(index)==6
    by=[];pairs=[];stats=[]
    for p in P:
        expired()
        name,rows,h,g,a,b,ctrl=load(index[p])
        assert p==name
        counts=mask_cells([rows[k] for k in g["pos"]],14)
        dev=np.arange(16,len(rows))
        stats.extend(head_stats(p,b,dev,g))
        z=reduce(a,2)
        out=dict(ids=[r["id"] for r in rows+h],scores={})
        for i,j in enumerate(TAPS):
            parts={}
            base=a[:,1,i]
            full=ctrl["full",j]
            active=base>=-1
            for col,arm in enumerate(LABELS):
                key=f"{arm}.b{j}"
                mat=a[:,col,i]
                s=z[:,col,i]
                out["scores"][key]=s.tolist()
                d,obs=record(p,392,rows,g,counts,mat,key,2,mode=arm,depth=j)
                diff=s-z[:,1,i]
                d.update(changed=np.sum(diff[dev]!=0),changed_fit=np.sum(diff[:16]!=0),
                         err=np.abs(diff[dev]).mean(),err_max=np.abs(diff).max(),
                         err_cells=np.max(np.abs(mat-base)),to_full=np.abs(mat[dev]-full[dev])[active[dev]].mean(),
                         normal=s[g["neg"]].mean(),fit_peak=s[:16].max())
                by.append(d)
                parts[arm]=d,obs
            for ref in BASE:
                for arm in LABELS:
                    if ref!=arm and (ref!="native_both" or arm=="split_both"):
                        pairs.append(dict(product=p,source=ref,mode=arm,depth=j,**effect(parts[ref],parts[arm])))
        save(p+".json",out)
    out=[];diffs=[];metrics=[]
    for j,arm in product(TAPS,LABELS):
        rows=[r for r in by if (r["depth"],r["mode"])==(j,arm)]
        d=macro(rows,["arm","mode","depth"])
        for k in "changed changed_fit err err_max err_cells to_full normal fit_peak".split():
            v=[r[k] for r in rows]
            d[k]=sum(v) if k.startswith("changed") else max(v) if k in ("err_max","err_cells") else np.mean(v)
        out.append(d)
        if j==23:
            print(arm,*(round(d[k],5) for k in "m14 tiny_roc05 auc_all micro fp win tiny_hit err_max to_full".split()))
        metrics.append(metric("X05","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
        for ref in BASE:
            v=[r for r in pairs if (r["depth"],r["mode"],r["source"])==(j,arm,ref)]
            if v:
                diffs.append(pooled(v,"source mode depth".split()))
    avg=[]
    for arm,j,pop in product(LABELS[1:],(8,16),("dev","tiny","normal")):
        v=[r for r in stats if (r["arm"],r["block"],r["pop"])==(arm,j,pop)]
        assert len(v)==6
        avg.append(dict(arm=arm,block=j,pop=pop,**{k:np.mean([r[k] for r in v]) for k in list(v[0])[4:]}))
    for k,v in (("macro",out),("effects",diffs),("product",by),("paired",pairs),("moments",avg),("stats",stats)):
        table(k+".csv",v)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,n=506,taps=TAPS,labels=LABELS,
         max_split_error=max(read(r)["max_split_error"] for r in index.values()),
         comparison="Arm minus source. Errors in macro.csv relative to split, to_full relative to complete 784 rows on selected sites.",
         moments="FP32 mass and conditional attention probes. RMS change relative to the same live inputs before output projection.",
         actual="All counterfactuals include an exact dense probe, so no speed or memory claims."))


if __name__=="__main__":
    main()
