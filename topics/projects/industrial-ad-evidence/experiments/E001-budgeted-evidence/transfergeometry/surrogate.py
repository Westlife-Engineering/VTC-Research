"""DINO38d2. Is the measured effect sensitive to mask shape at fixed area?"""
from math import ceil,sqrt
import numpy as np
from common import save,parent_file,expired
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import parents,read
from transfergeometry.rectangle import Rectangle
from transfergeometry.score import load,raw,trimmed
from vten.maskaudit import masks

def circle(h,w,q,m):
    # A ceil(sqrt(m)) square on the interior side fits this bounding box.
    R=ceil(1.5*(ceil(sqrt(m))+1))
    y,x=q
    yy=np.arange(max(0,int(y)-R),min(h,int(y)+R+1))
    xx=np.arange(max(0,int(x)-R),min(w,int(x)+R+1))
    d=(yy[:,None]-y)**2+(xx[None]-x)**2
    idx=np.argsort(d.ravel(),kind="stable")[:m]
    assert len(idx)==m and d.ravel()[idx[-1]]<R**2
    u,v=np.divmod(idx,len(xx))
    return yy[u]*w+xx[v]

def main():
    v,job=parents()[:2]
    assert v==V03
    engine=Rectangle(True)
    assert engine.meta["source"]==read(job)["compiler"]["source"]
    records=[]
    for p in CATS:
        z,cfg=load(job,p)
        _,rows=samples(p)
        dev=rows[16:]
        h,w=dev[0]["height"],dev[0]["width"]
        K=z["K"][1]
        canvas=np.zeros((h*w,3),bool)
        for s,(low,high) in enumerate(cfg["scales"]):
            with np.load(parent_file(read(job)["job"],f"{p}.{low}.npz")) as f:
                loc=f["high"][2,16:]
            u,alert=raw(z,s,"high",2,0,1)
            for i in np.flatnonzero(z["tiny"]):
                expired()
                r=dev[i]
                ids=masks(r)
                coords=np.stack(np.divmod(ids,w),1)
                center=coords.mean(0)
                nearest=coords[np.square(coords-center).sum(1).argmin()]
                pools=[ids,circle(h,w,center,len(ids)),circle(h,w,nearest,len(ids))]
                for j,m in enumerate(pools): canvas[m,j]=1
                x,y=[canvas[engine(h,w,high//14*15,loc[i],0,mode,K)[0]].sum(0) for mode in (0,1)]
                y=y if u[i,0,8] else x
                assert x[0]==u[i,0,0] and y[0]==u[i,3,0]
                for j,m in enumerate(pools):
                    records.append(dict(p=p,s=high,group=r["group"],light=r["source_lighting"],kind=j,mass=len(ids),
                       circle=x[j]/len(ids),inverse=y[j]/len(ids),delta=(y[j]-x[j])/len(ids),
                       half=int(2*y[j]>=len(ids))-int(2*x[j]>=len(ids)),overlap=canvas[m,0].sum()/len(ids)))
                for j,m in enumerate(pools): canvas[m,j]=False
    result=[]
    for high in (672,896):
        for reg in (True,False):
            for j,name in enumerate(("mask","centroid","nearest")):
                items=[r for r in records if r["s"]==high and (r["light"]=="regular")==reg and r["kind"]==j]
                weights=np.array([1 if reg else 1/(6 if r["p"]=="vial" else 5) for r in items])
                assert np.isclose(weights.sum(),35)
                result.append(dict(high=high,regular=reg,target=name,**{k:weights@[r[k] for r in items]/(1 if k=="half" else 35)
                    for k in ("circle","inverse","delta","half","overlap")}))
    trimmed("surrogate",result);trimmed("records",records)
    save("summary.json",dict(compiler=engine.meta,source=job,manifest=LOCK,
        note="overlap column is overlap / original mass at equal area, NOT intersection-over-union. nearest uses real pixel closest to centroid."))
if __name__=="__main__":
    main()
