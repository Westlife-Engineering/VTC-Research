"""D45a. After encoding: native rectangular budget, true and same-scene regular masks."""
from dataclasses import asdict
import numpy as np
from common import OUT,expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from scorecard import parents,read,table
from shiftlight.plan import PLAN,regular
from transfergeometry.rectangle import Rectangle
from transfergeometry.score import load
from vten.geometry import budgets
from vten.maskaudit import masks


def locations(site,n,h,w,k,engine):
    y,x=np.divmod(site,n)
    pos=(np.stack((y,x),1)+.5)*[h/n,w/n]
    distance=np.linalg.norm(pos[0]-pos[1])
    far=distance>np.sqrt(2*k/np.pi)
    disk=engine(h,w,n,site,False,0,k)[0]
    axis=engine(h,w,n,site,False,1,k)[0] if far else disk
    out=np.stack((disk,axis))
    assert out.min()>=0 and out.max()<h*w and all(len(np.unique(a))==k for a in out)
    return out,far


def product(job,anchor,p,engine):
    refs,rows=samples(p)
    dev=rows[16:]
    n=len(dev)
    info=read(job,p+".json")
    assert info["ids"]==[r["id"] for r in rows] and info["refs"]==[r["id"] for r in refs]
    z,_=load(anchor,p)
    y,tiny=z["y"],z["tiny"]
    assert np.array_equal(y,[r["label"] for r in dev]) and np.array_equal(tiny,[r["tiny"] for r in dev])
    (h,w),={(r["height"],r["width"]) for r in dev}
    k=budgets(h,w)[1]
    assert k==z["K"][1]
    reg=np.array(regular(rows))[16:]-16
    assert np.all(z["groups"]==z["groups"][reg]) and np.all(z["lights"][reg]=="regular")
    mask=np.zeros((h*w,2),bool)
    stored=dict(y=y,tiny=tiny,reg=reg,take=z["take"],lights=z["lights"],ids=z["ids"],height=h,width=w,k=k)
    coverage={}
    with np.load(parent_file(job,p+".npz")) as f:
        assert np.array_equal(f["reg"],regular(rows))
        stored.update(light=f["light"][16:],b3=f["b3"])
        for name,r in PLAN.items():
            tag=name+"."
            ix=f[tag+"ix"]
            scores=f[tag+"score"]
            peak=select(f[tag+"field"],r.side//14,"far32")
            np.testing.assert_array_equal(peak.positions,ix)
            np.testing.assert_array_equal(peak.score,scores)
            stored[tag+"score"]=scores
            stored[tag+"ix"]=ix[16:]
            stored[tag+"point"]=f[tag+"point"][16:]
            stored[tag+"far"]=np.zeros(n,bool)
            coverage[name]=np.zeros((n,2,2),int)
            if r.begin:
                keep=np.zeros((n,784),bool)
                keep[np.arange(n)[:,None],f[tag+"cells"][16:]]=True
                assert np.all(keep.sum(1)==r.k)
                stored[tag+"keep"]=keep
                stored[tag+"fine"]=np.zeros((n,2),int)
    for count in (98,392):
        for k0 in ("keep","score","point"):
            a,b=[stored[f"{key}{count}.{k0}"] for key in ("live","locked")]
            if k0=="keep":
                np.testing.assert_array_equal(a[reg],b)
            elif k0=="score":
                np.testing.assert_array_equal(a[:16],b[:16])
                np.testing.assert_array_equal(a[16:][reg],b[16:][reg])
            else:
                np.testing.assert_array_equal(a[reg],b[reg])
    assert not (stored["live98.keep"]&~stored["live392.keep"]).any()
    original={i:masks(dev[i]) for i in np.unique(reg[y])}
    for i in np.flatnonzero(y):
        expired()
        truth=masks(dev[i]);base=original[reg[i]]
        mask[truth,0]=True
        mask[base,1]=True
        counts=[]
        for q in (truth,base):
            dy,dx=np.divmod(q,w)
            cells=(2*dy+1)*28//(2*h)*28+(2*dx+1)*28//(2*w)
            counts.append(np.bincount(cells,minlength=784))
        cache={}
        for name,r in PLAN.items():
            tag=name+"."
            pts=stored[tag+"point"][i]
            grid=r.side//14*SUB
            key=grid,*pts
            if key not in cache:
                pix,far=locations(pts,grid,h,w,k,engine)
                cache[key]=(mask[pix].sum(1),far)
            coverage[name][i],stored[tag+"far"][i]=cache[key]
            if r.begin:
                stored[tag+"fine"][i]=np.array(counts)@stored[tag+"keep"][i]
        mask[truth,0]=False
        mask[base,1]=False
    old=z["area"][:,0,1,2,0,:,1,:]
    expected=np.where(old[:,0,8,None,None].astype(bool),old[:,1:2,:2],old[:,:1,:2])
    np.testing.assert_array_equal(coverage["672"],np.concatenate((old[:,:1,:2],expected),1))
    np.testing.assert_array_equal(stored["672.far"],old[:,0,8])
    totals=z["meta"][:,:2].astype(int)
    assert np.array_equal(totals[:,0],[r["mask_pixels"] for r in dev])
    stored.update(size=totals)
    for name,v in coverage.items():
        assert (v<=totals[:,None]).all()
        stored[name+".pixels"]=v
    np.savez_compressed(OUT/(p+".npz"),**stored)
    return dict(product=p,n=n,scenes=len(z["take"]),height=h,width=w,k=k,checked=coverage["672"].size)


def main():
    v03,job,anchor=parents()[:3]
    assert v03==V03 and read(job)["manifest"]==read(anchor)["manifest"]==LOCK
    assert read(job)["source"]==read(anchor)["job"]
    assert read(job)["plans"]=={k:asdict(v) for k,v in PLAN.items()}
    engine=Rectangle(True)
    assert engine.meta["source"]==read(anchor)["compiler"]["source"]
    checks=[product(job,anchor,p,engine) for p in CATS]
    table("verified.csv",checks)
    save("summary.json",dict(manifest=LOCK,source=job,anchor=anchor,verified=sum(r["checked"] for r in checks),
         compiler=engine.meta,shape=["circle","inverse"],mask=["frame","regular"]))


if __name__=="__main__":
    main()
