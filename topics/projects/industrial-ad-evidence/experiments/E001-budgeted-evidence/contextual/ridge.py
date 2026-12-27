"""O01. Estimate normal score at each cell from a disjoint region of that image.

The normal memory and encoder are inherited from M02. Regress only on
trainfit normals. Use all 16 for ranking, and two honest 8+8 splits to
study thresholded decisions without reusing the training targets.
"""
from itertools import product
import numpy as np
from common import expired,save,OUT
from contrast.score import P,NAMES,load
from evidence.verify import mask_cells
from scale.audit import macro,record,effect,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

ARMS=("raw","global","mean","demean","far","wrong","near","all")
FOLDS={"rank16":np.arange(16),"first8":np.arange(8),"last8":np.arange(8,16)}
SIDES=(392,672)
DEPTHS=(20,23)
MODELS=("3B","7B")


def matrix(y,x,mask,target,ratio):
    """Return ridge predictions, one Gram matrix per target location."""
    # y: fit x cell; x: item x cell. The target remains centered.
    # In dual form every solve is at most 16 by 16, with no inversion.
    gram=np.einsum("gc,ic,jc->gij",mask,y,y,optimize=True)
    lam=ratio*np.maximum(np.trace(gram,axis1=1,axis2=2)/(len(y)-1),1.e-12)
    gram+=lam[:,None,None]*np.eye(len(y))
    w=np.linalg.solve(gram,target.T[:,:,None])[:,:,0]
    coeff=(w@y)*mask
    return x@coeff.T


def masks(grid,radius):
    a=np.arange(grid*grid)
    xy=np.c_[a//grid,a%grid]
    dist=np.abs(xy[:,None]-xy).max(-1)
    return (dist>radius).astype(float),((dist>0)&(dist<=radius)).astype(float)


def variants(raw,fit,grid,ratio=1.):
    raw=raw.astype(float)
    assert raw.ndim==2 and raw.shape[1]==grid*grid
    center=raw[fit].mean(0)
    x=raw-center
    y=x[fit]
    far,near=masks(grid,1 if grid==14 else 2)
    assert np.all(far+near+np.eye(len(far))==1)
    result=dict(raw=raw,global_=raw-raw.mean(1,keepdims=True),mean=x,demean=x-x.mean(1,keepdims=True))
    result["global"]=result.pop("global_")
    result["far"]=x-matrix(y,x,far,y,ratio)
    result["wrong"]=x-matrix(y,x,far,np.roll(y,1,axis=0),ratio)
    result["near"]=x-matrix(y,x,near,y,ratio)
    result["all"]=x-matrix(y,x,np.ones_like(far),y,ratio)
    assert set(result)==set(ARMS)
    return result


def main():
    source=parents()[0]
    idx=read(source)["index"]
    records=[];contrasts=[];alarms=[];pair_alarms=[];results=[];metrics=[]
    for p,m,side in product(P,MODELS,SIDES):
        expired()
        name,size,model,rows,h,g,x,_=load(idx[p][str(side)][m])
        assert (p,m,side)==(name,model,size) and g["nfit"]==16
        grid=side//28
        counts=mask_cells([rows[i] for i in g["pos"]],grid)
        data={}
        n=len(rows);tiny=g["pos"][g["tiny"][g["pos"]]]
        for j,key in product(DEPTHS,FOLDS):
            expired()
            a=x[:,NAMES.index("b"+str(j))]
            fit=FOLDS[key];test=np.setdiff1d(np.arange(16),fit)
            methods=variants(a,fit,grid)
            seen={}
            for arm in ARMS:
                b=methods[arm]
                z=reduce(b,2)
                assert np.isfinite(z).all()
                tag=f"{m}.{side}.b{j}.{arm}"
                fields=dict(model=m,side=side,depth=j,mode=arm)
                data[f"{key}.{j}.{arm}"]=z
                if key=="rank16":
                    # record() also computes in-sample alerts. Never report those.
                    d,v=record(p,side,rows,g,counts,b,tag,2,model=m,depth=j,mode=arm)
                    seen[arm]=d,v
                    data[f"peak.{j}.{arm}"]=np.argsort(-b,axis=1,kind="stable")[:,:2]
                    records.append(d)
                    for ref in ("raw","mean"):
                        if ref in seen and arm!=ref and (ref=="raw" or arm in ("far","wrong","near","all","demean")):
                            contrasts.append(dict(product=p,source=ref,**fields,**effect(seen[ref],(d,v))))
                else:
                    assert len(fit)==len(test)==8 and not set(fit)&set(test)
                    cut=z[test].max()
                    pred=z>cut
                    seen[arm]=pred
                    alarms.append(dict(product=p,fold=key,arm=tag,cut=cut,**fields,tp=pred[g["pos"]].sum(),
                        micro=pred[tiny].sum(),fp=pred[g["neg"]].sum()))
                    for ref in ("raw","mean"):
                        if ref in seen and arm!=ref and (ref=="raw" or arm in ("far","wrong","near","all","demean")):
                            old=seen[ref]
                            diff=dict(product=p,fold=key,source=ref,**fields)
                            for field,ix in (("tp",g["pos"]),("micro",tiny),("fp",g["neg"])):
                                diff[field+"_up"]=(pred[ix]&~old[ix]).sum()
                                diff[field+"_down"]=(~pred[ix]&old[ix]).sum()
                            pair_alarms.append(diff)
        tag=f"{p}.{m}.{side}"
        np.savez(OUT/(tag+".npz"),**data)
        save(tag+".json",dict(ids=[r["id"] for r in rows+h],parent=idx[p][str(side)][m]))
    def strip(d):
        return {k:v for k,v in d.items() if k not in ("cut","micro","fp","tp","tiny_hit_alert") and
                not any(k.endswith(end) for end in ("_alert","_only","both_up","both_down","micro_up","micro_down",
                                                         "tp_up","tp_down","fp_up","fp_down"))}
    def pick(rows,fields):
        return [r for r in rows if all(r[k]==v for k,v in fields.items())]
    diffs=[];split=[];gaps=[]
    for m,side,j,arm in product(MODELS,SIDES,DEPTHS,ARMS):
        fields=dict(model=m,side=side,depth=j,mode=arm)
        a=pick(records,fields)
        d=strip(macro(a,["arm",*fields]))
        results.append(d)
        metrics.append(metric("O01","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
        if j==20:
            print(d["arm"],*(round(d[k],4) for k in "m14 tiny_roc05 tiny_pixel m14_hit win".split()))
        for ref in ("raw","mean"):
            q=pick(contrasts,dict(source=ref,**fields))
            if q:
                diffs.append(strip(pooled(q,["source",*fields])))
        for fold in ("first8","last8"):
            args=dict(fold=fold,**fields)
            q=pick(alarms,args)
            assert len(q)==6
            split.append(dict(**args,**{k:sum(r[k] for r in q) for k in ("tp","micro","fp")}))
            for ref in ("raw","mean"):
                q=pick(pair_alarms,dict(source=ref,**args))
                if q:
                    assert len(q)==6
                    gaps.append(dict(source=ref,**args,**{k:sum(r[k] for r in q) for k in q[0] if k.endswith(("_up","_down"))}))
    for name,data in (("macro",results),("effects",diffs),("alerts",split),("changes",gaps),
                      ("product",[strip(d) for d in records]),("product-gaps",[strip(d) for d in contrasts]),
                      ("product-alerts",alarms),("product-changes",pair_alarms)):
        table(name+".csv",data)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,products=P,n=506,folds={k:v.tolist() for k,v in FOLDS.items()},
        models=MODELS,sides=SIDES,depths=DEPTHS,arms=ARMS,
        penalty="Trace of centered training context Gram divided by nfit minus one.",
        support="All cells except Chebyshev radius 1 (392) or 2 (672). Near excludes self. All includes the target.",
        wrong="Rotate normal target rows by one within fit, keep normal context and all centering fixed.",
        rank="All 16 normal training images. No fitted alerts reported. m14 and ROC05 use development normals.",
        alert="Fit on one half, strictly exceed maximum of the other 8. Both directions separately."))


if __name__=="__main__":
    main()
