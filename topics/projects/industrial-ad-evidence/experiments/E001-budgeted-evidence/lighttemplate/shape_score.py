"""DINO60c3. Paired native sensor support and location at equal pixel counts."""
from math import lcm
import numpy as np
from common import expired,parent_file,save
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,H,W,SHAPES,bins
from mapfusion.subpixel import SUB
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.score import load
from vten.maskaudit import masks

K=8712

def disks(pts,nh,nw):
    """Nearest K original pixel centres. Exact rational distances with raster ties."""
    y,x=np.divmod(pts,nw)
    n=lcm(nh,nw)
    assert n<=1680 and (y<nh).all() and (y>=0).all()
    cy=(2*y+1)*H*(n//nh)
    cx=(2*x+1)*W*(n//nw)
    step=2*n
    for rad in (40,64,112,180):
        a=[]
        for i in range(2):
            v=cy[i]//step
            u=cx[i]//step
            yy=np.arange(max(0,v-rad),min(v+rad+1,H))
            xx=np.arange(max(0,u-rad),min(u+rad+1,W))
            dy=(2*yy+1)*n
            dx=(2*xx+1)*n
            def sq(j):
                return (dy[:,None]-cy[j])**2+(dx-cx[j])**2
            own,other=sq(i),sq(1-i)
            ok=(own<=(rad*step)**2)&(own+i<=other)
            a.append((own[ok],(yy[:,None]*W+xx)[ok]))
        d,pos=(np.concatenate(v) for v in zip(*a,strict=True))
        if len(pos)>=K:
            vals=pos[np.lexsort((pos,d))[:K]]
            assert np.unique(vals).size==K
            return vals
    raise AssertionError("insufficient search radius")


def compute(name,h,w,data,d,truth):
    n=len(d["y"]);reg=d["reg"];ii=np.arange(n)
    mass=np.zeros((n,3136),int);cell=np.zeros((n,784),int)
    for j,gt in truth.items():
        mass[j]=np.bincount(bins(gt,h,w),minlength=3136)
        cell[j]=np.bincount(bins(gt,h//2,w//2),minlength=784)
    np.testing.assert_array_equal(cell,mass.reshape(n,h//2,2,w//2,2).sum((2,4)).reshape(n,-1))
    np.testing.assert_array_equal(cell.sum(1),d["size"][:,0])
    order=np.argsort(-data[name+".b3"][16:],axis=1,kind="stable")
    den=np.maximum(1,cell.sum(1))
    other=(d["lights"][:,None]==d["lights"][None,:])&(~np.eye(n,dtype=bool))
    assert (other.sum(1)==18).all()
    controls={}
    keep={}
    for k in (98,392):
        keep[k]=z=np.zeros_like(cell,bool)
        z[ii[:,None],order[:,:k]]=True
        if name=="square":
            np.testing.assert_array_equal(z,d[f"live{k}.keep"])
            np.testing.assert_array_equal((z*cell).sum(1),d[f"live{k}.fine"][:,0])
        pref=f"b3_{k}_"
        controls[pref+"cover"]=(z*cell).sum(1)/den
        controls[pref+"locked"]=(z*cell[reg]).sum(1)/den[reg]
        controls[pref+"other"]=((other.astype(float)@z)*cell).sum(1)/(den*18)
        controls[pref+"stable"]=(z&z[reg]).sum(1)/k
    field=data[name+".field"][16:]
    mask=np.zeros(W*H,bool)
    cache={}
    for key in ("square","sensor"):
        tag=name+"."+key+"."
        score=data[tag+"score"]
        train=score[:16]
        mean,sd,threshold=train.mean(),train.std(),train.max()
        assert sd>0
        z=(field-mean)/sd
        peak1=np.where(mass>0,z,-np.inf).max(1)
        peak2=np.where(mass==0,z,-np.inf).max(1)
        s=score[16:]
        ix=data[tag+"ix"][16:]
        y,x=np.divmod(ix,w)
        marks=(mass[ii[:,None],ix]>0)
        groups=(y//2)*(w//2)+x//2
        flag=s>threshold
        out=dict(controls, count_alarm=flag,margin=(s-threshold)/sd,
            count_up=flag&~flag[reg],count_down=~flag&flag[reg],raw=s,
            count_peak=marks.sum(1),count_first=marks[:,0],peak_in=np.where(d["y"],peak1,0.),
            peak_out=peak2,gap=np.where(d["y"],peak1-peak2,0.),touched=(mass>0).sum(1))
        for k in keep:
            selected=keep[k][ii[:,None],groups]
            out[f"count_kept{k}"]=(marks&selected).sum(1)
            out[f"count_off{k}"]=(~marks&selected).sum(1)
        for head in ("center","point"):
            px=np.zeros((n,2),int)
            pts=data[tag+head][16:]
            for i,gt in truth.items():
                expired()
                idx=i,*pts[i]
                if idx not in cache:
                    ids=disks(pts[i],h*SUB,w*SUB)
                    counts=[]
                    for m in (gt,truth[reg[i]]):
                        mask[m]=True
                        counts.append(mask[ids].sum())
                        mask[m]=False
                    cache[idx]=counts
                px[i]=cache[idx]
            if key==name=="square" and head=="point":
                np.testing.assert_array_equal(px,d["b11.pixels"][:,0])
            a=px[:,0]/den
            out[head]=a
            out[head+"_locked"]=px[:,1]/den[reg]
            out[head+"_joint"]=a*flag
            out["count_"+head+"_hit"]=a>0
            out["count_"+head+"_half"]=a>=.5
            out["count_"+head+"_joint"]=flag&(a>=.5)
        yield key,out,dict(arm=name,metric=key,mean=mean,sd=sd,threshold=threshold,
                train_argmax=train.argmax(),peak=(threshold-mean)/sd)


def main():
    v03,job,geo,c1,c2=parents()[:5]
    assert v03==V03 and read(c2)["c1"]==c1 and read(c2)["geo"]==geo and read(c2)["source"]==job
    assert read(c2)["manifest"]==read(geo)["manifest"]==LOCK
    refs,rows=samples(P)
    assert read(c2)["refs"]==[r["id"] for r in refs] and read(c2)["ids"]==[r["id"] for r in rows]
    d=load(geo,P)
    assert int(d["k"])==K
    take=d["take"]
    assert np.all(take[:,0]==d["reg"][take[:,0]])
    truth={i:masks(rows[16+i]) for i in np.flatnonzero(d["y"])}
    tiny=d["tiny"][take[:,0]]
    small=d["size"][take[:,0],0]*3136<=H*W
    y=d["y"][take[:,0]]
    strata=dict(tiny=tiny,le1=tiny&small,gt1=tiny&~small,normal=~y,other=y&~tiny)
    assert [int(a.sum()) for a in strata.values()]==[8,2,6,4,7]
    with np.load(parent_file(c2,P+".npz")) as f:
        data={k:f[k] for k in f.files}
    detail=[];tot=[];params=[];individual=[];conditions=[]
    for name,(nh,nw) in SHAPES.items():
        for key,out,param in compute(name,nh,nw,data,d,truth):
            params.append(param)
            for light,ix in (("regular",take[:,:1]),("shifted",take[:,1:])):
                meta=dict(arm=name,metric=key,light=light)
                avg={k:v[ix].mean(1) for k,v in out.items()}
                for group,sel in strata.items():
                    sample={k:v[sel].sum() if k.startswith("count_") else v[sel].mean() for k,v in avg.items()}
                    tot.append(dict(**meta,group=group,n=sel.sum(),**sample))
                for j in range(len(take)):
                    individual.append(dict(**meta,scene=j,tiny=int(tiny[j]),positive=int(y[j]),
                        **{k:v[j] for k,v in avg.items()}))
            for light in sorted(set(d["lights"])):
                il=np.flatnonzero(d["lights"]==light)
                for cat,ok in (("tiny",d["tiny"]),("normal",~d["y"])):
                    val=il[ok[il]]
                    row={q:v[val].sum() if q.startswith("count_") else v[val].mean() for q,v in out.items()}
                    conditions.append(dict(arm=name,metric=key,light=light,group=cat,n=len(val),**row))
            for i in range(len(d["y"])):
                detail.append(dict(arm=name,metric=key,id=d["ids"][i],light=d["lights"][i],
                        **{q:v[i] for q,v in out.items()}))
    for name,records in dict(aspect=tot,scene=individual,threshold=params,conditions=conditions,frame=detail).items():
        table(name+".csv",records)
    dump_metrics([metric("DINO60c3","AD2-sheet-metal",a["arm"]+"."+a["light"],
        "mask_cover",a["b3_98_cover"],"ratio","aspect.csv") for a in tot if a["metric"]=="square" and a["group"]=="tiny"])
    save("summary.json",dict(source=c2,c1=c1,geo=geo,manifest=LOCK,n=19,tiny=8,normal=4,k=K,
        regression="B3 kept+coverage, B11 VH sensor count on frame and regular masks for normalized far32."))

if __name__=="__main__":
    main()
