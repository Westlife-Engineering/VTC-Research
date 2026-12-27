"""D80b. Check inverse-mapped ordered delivery against the native D71 result."""
from contextlib import ExitStack
import csv
import numpy as np
from aperture.extract import WHICH,route
from aperture.input import WINDOWS,SETS
from common import OUT,expired,parent_file,save
from reexpand.dense import centers,head
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents,read,table
from shiftphase.design import sources,SHIFTS
from shiftphase.geometry import Ordered,box
from shiftphase.score import pixels,labels,visible

GROUPS={"base":(0,),"h7":(1,2),"h14":(3,4),"v7":(9,10)}
OUTCOMES=("half","pure","micro","tp","fp","hit","jcover","allhalf","flip","pure_flip","alert_flip",
          "common","neither","pure_common","up","down","pixel_overlap","m14","m14_half","fixed_alert_half")


def assess(dev,side,w,f,layout,engine,review,orig,digests):
    tiny,pos,truth=labels(dev)
    count=len(dev)
    arrays={}
    details=[]
    for j in WHICH:
        expired()
        kind,dy,dx=SHIFTS[j]
        stem=f"{layout}.{j}."
        s,pt,ix,near,t=[f[stem+k] for k in ("s","point","ix","near","third")]
        assert len(s)==16+count and len(visible(truth,count,box(side,kind,dy,dx)))==count
        assert visible(truth,count,box(side,kind,dy,dx))[tiny].all()
        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
        mu,sd,cut=s[:16].mean(),s[:16].std(),s[:16].max()
        np.testing.assert_array_equal(pt,centers((near.astype(float)-mu)/sd,ix,t,side//14,w))
        order,cov,margin,secure,digest=pixels(engine,review,pt[16:],side,kind,dy,dx,truth)
        pred=s[16:]>cut
        pure=tiny&(cov>=.5)
        h=pred&pure
        if j==0:
            base=dict(p=pure,h=h,flag=pred,px=order,cut=cut)
        v=np.array([len(np.intersect1d(x,y,assume_unique=True))/2048.
                    for x,y in zip(order,base["px"],strict=True)])
        m14=tiny*alerts(s[16:,None]>s[16:][~pos],14)
        z=dict(half=h,pure=pure,micro=pred&tiny,tp=pred&pos,fp=pred&~pos,hit=pred&tiny&(cov>0),
               jcover=pred*tiny*cov,allhalf=pred&(cov>=.5),flip=h!=base["h"],pure_flip=pure!=base["p"],
               alert_flip=tiny&(pred!=base["flag"]),common=h&base["h"],neither=tiny&~h&~base["h"],
               pure_common=pure&base["p"],up=h&~base["h"],down=base["h"]&~h,pixel_overlap=v*tiny,
               m14=m14,m14_half=m14*pure,fixed_alert_half=pure&(s[16:]>base["cut"]))
        assert np.all((z["flip"].astype(int)+z["common"]+z["neither"])==tiny)
        if layout=="native":
            key=f"{j}."+("base" if j==0 else "QR")+".fit."
            assert digest==digests[j]
            for k in ("half","pure","micro","tp","fp","hit","jcover","allhalf","flip","m14","m14_half"):
                np.testing.assert_array_equal(z[k],orig[key+k])
        arrays[j]=np.stack([z[k] for k in OUTCOMES],axis=1)
        details.append(dict(arm=layout,index=j,dx=dx,dy=dy,cut=cut,mean=mu,sd=sd,digest=digest,
                    **dict(zip(OUTCOMES,arrays[j].sum(0),strict=True))))
    return details,arrays


def main():
    core,axis,history=parents()[:3]
    cfg=read(core)
    mode=cfg["mode"]
    source=cfg["source"]
    side=route(mode).side
    baseline=read(history)
    assert baseline["source"]==cfg["anchor"] and baseline["mode"]==mode
    digests={}
    with parent_file(history,"by.csv").open() as f:
        for r in csv.DictReader(f):
            if r["t"]=="fit" and r["condition"] in ("base","QR") and int(r["index"]) in WHICH:
                digests[r["product"],int(r["index"])]=r["pixels"]
    assert len(digests)==6*len(WHICH)
    for job,group in zip((core,axis),SETS,strict=True):
        info=read(job)
        assert info["group"]==group and set(info["weights"])==set(SETS[group]) and not info["probe"]
        assert info["mode"]==mode and info["anchor"]==cfg["anchor"] and info["source"]==source
        assert info["shifts"]==list(WHICH) and info["fit"]==cfg["fit"]
    engine=Ordered()
    review=Review()
    assert baseline["engine"]["source"]==engine.meta["source"]
    details=[]
    for p,(rows,refs) in sources(source).items():
        w=head(cfg["fit"],p)
        ids=[r["id"] for r in rows]
        assert read(history,p+".json")==dict(ids=ids[16:])
        out={}
        with ExitStack() as stack:
            old=stack.enter_context(np.load(parent_file(history,p+".npz")))
            for job,group in zip((core,axis),SETS,strict=True):
                assert read(job,p+".json")==dict(ids=ids,refs=[r["id"] for r in refs])
                f=stack.enter_context(np.load(parent_file(job,p+".npz")))
                for a in SETS[group]:
                    tests,new=assess(rows[16:],side,w,f,a,engine,review,old,{i:digests[p,i] for i in WHICH})
                    out[a]=np.stack([new[i] for i in WHICH])
                    details.extend(dict(mode=mode,product=p,**z) for z in tests)
        assert set(out)==set(WINDOWS)
        save(p+".json",dict(ids=ids[16:]))
        np.savez_compressed(OUT/(p+".npz"),**out)
        print(mode,p,len(out),flush=True)
    table("stats.csv",details)
    save("summary.json",dict(source=source,inputs=[core,axis,history],mode=mode,side=side,verified=506*len(WHICH),
        labels=OUTCOMES,which=WHICH,windows=WINDOWS,geometry=engine.meta,review=review.meta,
        design="T16. Shift both bank and query and refit. Joint delivery denominators include unreported items."))


if __name__=="__main__":
    main()
