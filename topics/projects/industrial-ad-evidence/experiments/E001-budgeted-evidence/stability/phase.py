"""W10. Measure out-of-phase edge energy on exactly the same physical pixels."""
import numpy as np
from scipy.stats import spearmanr
from common import EXPAND,expired,save
from scorecard import parents,read,table
from stability.offsets import population
from stability.intervene import motions,raster
from stability.intervene_score import load_maps
from vision.analyze import reduce


def profile(row):
    rgb=raster(row)[56:728,56:728].astype(np.float64)
    y=.299*rgb[:,:,0]+.587*rgb[:,:,1]+.114*rgb[:,:,2]
    z=y[70:602,70:602]
    xenergy=((z-y[70:602,69:601])**2).sum(0).reshape(38,14).sum(0)
    yenergy=((z-y[69:601,70:602])**2).sum(1).reshape(38,14).sum(0)
    return np.stack([xenergy,yenergy])


def rho(x,y):
    if len(set(x))==1 or len(set(y))==1:
        return None
    return float(spearmanr(x,y).statistic)


def study(runs,p,offsets):
    _,seq=population(p)
    records=read(offsets,p+".json")[8:]
    assert [z["id"] for z in records]==[r["id"] for r in seq]
    dev=np.array([i for i,r in enumerate(seq) if r["role"]=="dev" and not r["label"]])
    take=np.r_[np.arange(32),dev]
    fields=[]
    for i in take:
        expired()
        fields.append(profile(seq[i]))
    e=np.stack(fields)
    total=e.sum((1,2))
    assert (total>0).all()
    n=len(e)
    xidx=np.arange(n)
    def strength(arm):
        dx,dy=np.asarray([motions(records[i])[arm] for i in take]).T
        return np.stack([(e[xidx,0,(k-dx)%14]+e[xidx,1,(k-dy)%14])*14/total for k in range(14)],axis=1)
    origin=strength("raw")
    assert np.allclose(origin.mean(1),1)
    assert np.array_equal(origin,strength("grid"))
    results=[];phase=[];summary=[]
    mask=np.arange(n)>=32
    use={"dev":mask,"train":~mask}
    both=mask.copy()
    for model,run in zip(("3B","7B"),runs,strict=True):
        arrays=load_maps(run,model,p,seq)
        vals={k:reduce(v[take],6) for k,v in arrays.items()}
        both&=vals["raw"]>vals["raw"][:32].max()
        for tag,sel in use.items():
            for key,score in vals.items():
                f=strength(key)
                if key=="raw":
                    delta=score[sel]
                    g=f[sel]
                else:
                    delta=(score-vals["raw"])[sel]
                    g=(f-origin)[sel]
                rhos=[rho(u,delta) for u in g.T]
                valid=[x for x in rhos if x is not None]
                results.append(dict(product=p,tower=model,group=tag,arm=key,n=int(sel.sum()),
                                    seam=rhos[0],inside=rhos[7],best=max(valid) if valid else None,
                                    best_offset=rhos.index(max(valid)) if valid else None,
                                    score_change=float(delta.mean()),seam_change=float(g[:,0].mean())))
                phase.append(dict(product=p,tower=model,group=tag,arm=key,
                                  **{f"shift_{j}":r for j,r in enumerate(rhos)}))
    x=14*e[:,0,0]/e[:,0].sum(1)
    y=14*e[:,1,0]/e[:,1].sum(1)
    for tag,part in (("train",~mask),("dev",mask),("shared",both),("other",mask&~both)):
        if part.any():
            summary.append(dict(product=p,group=tag,n=int(part.sum()),energy=float(total[part].mean()/532**2),
                            seam=float(origin[part,0].mean()),inside=float(origin[part,7].mean()),
                            horizontal_difference=float(x[part].mean()),vertical_difference=float(y[part].mean())))
    return results,phase,summary


def main():
    offsets,a,b,prior=parents()
    assert read(prior)["group"]==5
    products=("end_cap",) if read(a)["cohort"]=="end_cap" else EXPAND[1:]
    results=[];phase=[];groups=[]
    for p in products:
        r,t,g=study((a,b),p,offsets)
        results.extend(r)
        phase.extend(t)
        groups.extend(g)
    table("edges.csv",results)
    table("phases.csv",phase)
    table("exposure.csv",groups)
    save("summary.json",dict(products=products,energy=groups,support=532,
                             metric="rank association with edge energy; raw is level; every other arm is paired change"))


if __name__=="__main__":
    main()
