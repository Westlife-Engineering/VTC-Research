"""D66a. Post-lock transport of peak-location probabilities and native defect exposure."""
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from peakbudget.fit import MODELS,NAMES
from scorecard import parents,read


def count(rows):
    yes=np.asarray([bool(r["label"]) for r in rows])
    out=np.zeros((len(yes),784))
    out[yes]=mask_cells([r for r in rows if r["label"]],28).reshape(yes.sum(),784)
    denom=np.maximum(1,out.sum(1))
    return out/denom[:,None]


def actions(fit,p,fold,n):
    selected=np.zeros((n,len(NAMES)),bool)
    sides=np.full(n,-1)
    for h in (0,1):
        with np.load(parent_file(fit,f"{p}-{fold}.mean.{h}.npz")) as f:
            ix=f["ix"]
            selected[ix]=f["quota"][16:-56]
            sides[ix]=h
    assert np.all(sides>=0)
    return selected,sides


def main():
    fit,source,audit,*rawjobs=parents()
    assert read(audit)["firstgroup_changed"]==0
    records=[];alloc=[];summary=[]
    for p in P:
        rows=groups(p)[0][16:]
        ids=[r["id"] for r in rows]
        types=np.array(["tiny" if r["tiny"] else "large" if r["label"] else "normal" for r in rows])
        truth=count(rows)
        n=len(ids)
        dev=slice(16,16+n)
        ii=np.arange(n)
        for fold,job in enumerate(rawjobs):
            expired()
            assert read(job,p+".json")["ids"][dev]==ids
            stem=f"{p}-{fold}"
            with np.load(parent_file(job,p+".npz")) as f:
                pair=f["s784.b11.ix"][dev].astype(int)
                early=f["aligned"][dev]
            y=(pair//56//2)*28+pair%56//2
            rank=np.argsort(np.argsort(-early,axis=1,kind="stable"),axis=1)
            low=rank<98
            gain=(rank>=98)&(rank<392)
            peak0=low[ii[:,None],y].mean(1)
            peak1=gain[ii[:,None],y].mean(1)
            mask0=(truth*low).sum(1)
            mask1=(truth*gain).sum(1)
            take,sides=actions(fit,p,fold,n)
            with np.load(parent_file(fit,stem+".predict.npz")) as f:
                dist=f["prob"][dev]
                scores=f["scores"][dev]
                mass=f["mass"][dev]
            np.savez_compressed(OUT/(stem+".truth.npz"),peak0=peak0,peak1=peak1,mask0=mask0,mask1=mask1,
                                pred=mass[:,0],types=types,sides=sides)
            for j,name in enumerate(MODELS):
                pr=dist[:,:,j]
                ce=-np.log(pr[ii[:,None],y]).mean(1)
                best=np.argsort(-pr,axis=1,kind="stable")[:,:98]
                keep=((best[:,:,None]==y[:,None]).any(1)).mean(1)
                if name=="uniform":
                    keep[:]=.125
                if name=="raw":
                    np.testing.assert_array_equal(keep,peak0)
                for kind in np.unique(types):
                    sub=types==kind
                    records.append(dict(product=p,fold=fold,kind=kind,model=name,n=sub.sum(),
                      ce=ce[sub].sum(),preserve=keep[sub].sum(),actual=peak1[sub].sum(),estimated=mass[sub,j].sum(),
                      mse=((mass[sub,j]-peak1[sub])**2).sum(),peak_orig=peak0[sub].sum(),
                      truth_orig=mask0[sub].sum(),truth_add=mask1[sub].sum()))
            for exposed,values in (("peak",peak1),("area",mask1)):
                for j,name in enumerate(NAMES):
                    s=take[:,j]
                    for kind in np.unique(types):
                        sub=types==kind
                        if kind=="normal" and exposed=="area":
                            continue
                        def value(h):
                            mask=(sides==h)&sub
                            return (s[mask].mean()*values[mask].sum() if mask.any() else 0.)
                        actual=values[s&sub].sum()
                        rand=sum(value(h) for h in (0,1))
                        alloc.append(dict(product=p,fold=fold,kind=kind,model=name,what=exposed,n=sub.sum(),
                                          selected=(s&sub).sum(),exposure=values[sub].sum(),got=actual,
                                          random=rand,gain=actual-rand))
    for name,log,keys in (("space",records,["kind","model"]),("assign",alloc,["kind","what","model"])):
        df=pd.DataFrame(log)
        df.to_csv(OUT/(name+"-full.csv"),index=False)
        q=df.drop(columns="product").groupby(keys+["fold"]).sum()
        if name=="space":
            q=q.div(q.n,axis=0).assign(n=q.n)
        q.groupby(level=keys).mean().reset_index().to_csv(OUT/(name+".csv"),index=False)
    save("summary.json",dict(inputs=parents(),products=P,folds=len(rawjobs),items=506))


if __name__=="__main__":
    main()
