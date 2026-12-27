"""D73a. Freeze crossover centers. No access to labels or masks for real queries."""
import numpy as np
from common import OUT,expired,save
from contrast.score import P
from headscale.commonfit import loadsets,train,predict,features,headpos,real
from headscale.extract import PATHS,MAIN
from mapfusion.subpixel import SUB
from reexpand.dense import head
from scorecard import read,parents,table
from subpatch.features import quantize

SOURCES=("old",*PATHS)


def plan():
    for k in SOURCES:
        for feat in ("VH","V","H"):
            yield k+"."+feat,(k,feat,"near")
        if k in MAIN:
            yield k+".matchedRows",(k,"VH","common")


def controls(x):
    return {"zero":np.zeros((len(x),2)),"median":x[:,402:404]}


def location(model,x):
    return {**controls(x),**{arm:predict(x,model[arm],params[1]) for arm,params in plan()}}


def main():
    fit,full,native,regression=parents()[:4]
    jobs=parents()[4:10]
    assert read(regression)["exact"]
    data=loadsets(fit,jobs)
    record=[];inputs=[];simulation=[]
    for p in P:
        expired()
        test=data[p]
        trained={a:train(data,p,*params) for a,params in plan()}
        for a,b in zip(trained["old.VH"][:2],head(fit,p),strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0)
        assert len({trained[k+".matchedRows"][2] for k in MAIN})==1
        checkpoints={}
        for arm,(w,b,n) in trained.items():
            record.append(dict(product=p,head=arm,n=n,dim=len(w),norm=np.linalg.norm(w)))
            checkpoints[arm+".weight"]=w
            checkpoints[arm+".bias"]=b
        np.savez_compressed(OUT/(p+".models.npz"),**checkpoints)
        for k,v in test.items():
            good=v["near"]
            inputs.append(dict(product=p,source=k,rows=len(good),first=good[::2].sum(),second=good[1::2].sum(),
                               either=good.reshape(-1,2).any(1).sum(),both=good.reshape(-1,2).all(1).sum(),
                               n=good.sum(),common=v["common"].sum() if k in MAIN else -1))
        predictions={}
        for k in MAIN:
            s,ix,v,t,point=real(k,full,native,p)
            x=features((s,ix,v,t))
            estimates=location(trained,x)
            n=PATHS[k].side//14
            for arm,d in estimates.items():
                z=headpos(ix,n,d)
                if arm=="old.VH":
                    np.testing.assert_array_equal(point,z)
                predictions[k+"."+arm]=z
            print(p,k,len(estimates),sum(np.any(predictions[k+"."+k+".VH"]!=point,axis=1)),flush=True)
        np.savez_compressed(OUT/(p+".points.npz"),**predictions)
        for fold in range(2):
            expired()
            models={a:train(data,p,*params,fold=fold) for a,params in plan()}
            for k in MAIN:
                v=test[k]
                n=PATHS[k].side//14
                sel=(v["base"]%2==fold)&v["near"]
                target=v["tag"][sel]
                for arm,d in location(models,v["x"][sel]).items():
                    out=quantize(d)/SUB
                    error=np.linalg.norm(out-target,axis=1)
                    simulation.append(dict(product=p,source=k,head=arm,fold=fold,n=len(error),
                                error_grid=error.sum(),error_px=error.sum()*1024/n,close=(error<.2).sum()))
    table("inputs.csv",inputs)
    table("models.csv",record)
    table("simulation.csv",simulation)
    save("summary.json",dict(inputs=parents(),fit=fit,full=full,native=native,jobs=jobs,heads=list(estimates),
         products=list(P),templates="Synthetic test holds out product plus base parity across products",
         points="Hold one product out, no real annotations during fit",penalty=.1))


if __name__=="__main__":
    main()
