"""D71. Inverse-map review positions; preserve the original mask and denominator."""
from pathlib import Path
import csv,sys
import numpy as np
from common import parent_file,save,OUT,expired,sha
from evidence.verify import mask_pixels
from mapfusion.subpixel import SUB
from reexpand.dense import centers,head
from reexpand.stage import Route
from reviewpath.cpu import Review
from reviewpath.live import style
from scale.score import alerts
from scorecard import parents,read,table,roc_weights
from shiftphase.design import SHIFTS,MODES,sources
from shiftphase.geometry import Ordered,box
from shiftphase.retained import overlap


def transform(pair,n,side,dy,dx):
    return (np.stack(np.divmod(pair,n),axis=-1)+.5)*(1024/n)-np.array([dy,dx])*(1024/side)


def labels(dev):
    tiny=np.array([v["tiny"] for v in dev],bool)
    pos=np.array([v["label"] for v in dev],bool)
    coord={}
    for i in np.flatnonzero(pos):
        row=dev[i]
        y,x=mask_pixels(row["mask_path"],row["mask_sha256"])
        assert len(x)==row["mask_pixels"]
        coord[i]=(y,x,y*1024+x)
    return tiny,pos,coord


def visible(truth,size,region):
    y0,y1,x0,x1=region
    v=np.ones(size,bool)
    for i,(y,x,_) in truth.items():
        v[i]=np.all((y>=y0)&(y<y1)&(x>=x0)&(x<x1))
    return v


def pixels(engine,review,pt,side,kind,dy,dx,truth):
    n=side//14*SUB
    active=box(side,kind,dy,dx)
    y0,y1,x0,x1=active
    area=np.stack([engine(t,side,kind,dy,dx) for t in pt])
    if not (dy or dx) and kind=="mirror":
        original=np.stack([review(t,n,style(t,n,"inverse")) for t in pt])
        np.testing.assert_array_equal(area,original)
    y,x=np.divmod(area,1024)
    assert np.all((y>=y0)&(y<y1)&(x>=x0)&(x<x1))
    margin=np.minimum.reduce([y-y0,y1-1-y,x-x0,x1-1-x]).min(1)
    secure=np.minimum.reduce([y,1023-y,x,1023-x]).min(1)>=64
    ordered=np.sort(area,axis=1)
    assert (np.diff(ordered,axis=1)>0).all()
    q=np.zeros(len(pt))
    for i,(_,_,mask) in truth.items():
        q[i]=np.isin(ordered[i],mask,assume_unique=True).sum()/len(mask)
    return ordered,q,margin,secure,sha(area.astype("<i4").tobytes())


def summarize(items,tiny,normal):
    values={}
    for name,value in items.items():
        if name in ("score","point","ix","s","refit","cut","baseline_cut"):
            continue
        v=value.sum()
        if name in ("m14","roc05","m14_half","roc05_half"):
            v/=tiny.sum()
        values[name]=v
    return values


def audit(f,mode,side,model,p,dev,old,engine,review):
    n=side//14*SUB
    tiny,pos,truth=labels(dev)
    neg=~pos
    safe=visible(truth,len(dev),(43,981,43,981))
    stats=[];raw={"tiny":tiny,"pos":pos,"safe":safe}
    base=None
    for j,(kind,dy,dx) in enumerate(SHIFTS):
        expired()
        if dy==dx==0:
            base=None
        for label in (("base",) if base is None else ("Q","R","QR")):
            k=f"{j}.{label}."
            shift_y,shift_x=(dy,dx) if "Q" in label else (0,0)
            seen=visible(truth,len(dev),box(side,kind,shift_y,shift_x))
            s,near,ix,t,record=[f[k+x] for x in ("s","near","ix","third","point")]
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            assert len(s)==len(dev)+16
            if label=="base":
                base=dict(s=s,pix=None)
            own=s[:16];fixed=base["s"][:16]
            q=s[16:];prior=base["s"][16:]
            m14=alerts(q[:,None]>q[neg],14)
            roc=roc_weights(q,np.flatnonzero(neg))
            buf=None
            for mode_t,tr in (("fit",own),("lock",fixed)):
                point=centers((near.astype(float)-tr.mean())/tr.std(),ix,t,side//14,model)
                if mode_t=="fit":
                    np.testing.assert_array_equal(point,record)
                pt=point[16:]
                if buf is None or not np.array_equal(pt,buf[0]):
                    buf=pt,pixels(engine,review,pt,side,kind,shift_y,shift_x,truth)
                pix,cov,margin,secure,sha_pixels=buf[1]
                alert=q>tr.max()
                refit=q>own.max()
                maintain=q>fixed.max()
                loc=(cov>=.5)&tiny
                joint=alert&loc
                xy=transform(pt,n,side,shift_y,shift_x)
                grid=transform(ix[16:],side//14,side,shift_y,shift_x)
                if base["pix"] is None:
                    base.update(pix=pix,alert=alert,loc=loc,joint=joint,secure=secure,xy=xy,grid=grid)
                original=base["alert"]
                common=alert&original
                inter=np.asarray([np.intersect1d(a,b,assume_unique=True).size/2048.
                                  for a,b in zip(pix,base["pix"],strict=True)])
                inner=secure&base["secure"]&safe&tiny
                first=np.linalg.norm(xy[:,0]-base["xy"][:,0],axis=-1)
                firstpatch=np.linalg.norm(grid[:,0]-base["grid"][:,0],axis=-1)
                change=(joint!=base["joint"])
                prefix=k+mode_t+"."
                items=dict(score=q,point=pt,ix=ix[16:],micro=alert&tiny,fp=alert&neg,tp=alert&pos,pure=loc,
                    cover=tiny*cov,half=joint,jcover=alert*tiny*cov,allhalf=alert&(cov>=.5),
                    hit=alert&tiny&(cov>0),m14=m14*tiny,m14_half=m14*loc,roc05=roc*tiny,roc05_half=roc*loc,
                    fp_new=neg&alert&~original,fp_lost=neg&~alert&original,
                    tiny_new=tiny&alert&~original,tiny_lost=tiny&~alert&original,
                    pure_new=loc&~base["loc"],pure_lost=base["loc"]&~loc,
                    gain=joint&~base["joint"],loss=base["joint"]&~joint,flip=change,
                    common=tiny&common,common_gain=common&loc&~base["loc"],common_loss=common&base["loc"]&~loc,
                    overlap=tiny*inter,overlap_neg=neg*inter,overlap_common=tiny*common*inter,
                    miss_first=tiny&(first>32),drift_patch=tiny&(firstpatch>32),same_patch=tiny&(firstpatch<1.e-8),
                    clipped=tiny&~seen,clipped_pos=pos&~seen,visible_flip=change&seen,
                    common_safe=tiny&safe,safe_gain=joint&~base["joint"]&safe,safe_loss=base["joint"]&~joint&safe,
                    inner=inner,inner_gain=joint&~base["joint"]&inner,inner_loss=base["joint"]&~joint&inner,
                    touches=tiny&(margin==0),edge_changes=change&(margin==0),
                    threshold_net=(refit.astype(int)-maintain)*loc,
                    shift_score=tiny*(q-prior)/fixed.std(),absolute_score=tiny*np.abs(q-prior)/fixed.std(),
                    absolute_score_neg=neg*np.abs(q-prior)/fixed.std())
                raw.update({prefix+x:v for x,v in items.items()})
                raw[prefix+"tr"]=tr
                if mode_t=="fit":
                    fit_loc=loc
                    fit_pts=pt
                stats.append(dict(mode=mode,product=p,index=j,kind=kind,dy=dy,dx=dx,condition=label,t=mode_t,
                    n=len(dev),tiny=tiny.sum(),normal=neg.sum(),pixels=sha_pixels,
                    original_cut=fixed.max(),own_cut=own.max(),cut_sigma=(own.max()-fixed.max())/fixed.std(),
                    same_argmax=int(own.argmax()==fixed.argmax()),sd_ratio=own.std()/fixed.std(),
                    changed_xy=np.any(fit_pts!=pt,axis=1).sum(),vh_net=(maintain*(fit_loc.astype(int)-loc)).sum(),
                    **summarize(items,tiny,neg)))
                if j==0:
                    u=stats[-1]
                    for a,b in (("micro","T_micro"),("fp","T_fp"),("pure","pure"),("half","T_half2048"),
                                ("jcover","T_cover2048"),("m14","m14"),("roc05","roc05"),
                                ("m14_half","m14_half"),("roc05_half","roc05_half"),("hit","T_hit2048")):
                        np.testing.assert_allclose(u[a],float(old[b]),rtol=0,atol=1.e-10)
                assert np.array_equal(joint.astype(int)-base["joint"],items["gain"].astype(int)-items["loss"])
    return stats,raw


def main():
    mainjob,u,v,extract,geom,history=parents()[:6]
    config=read(extract)
    mode,=config["modes"]
    assert not config["probe"] and config["verified"]==602
    assert config["shifts"]==list(map(list,SHIFTS)) and config["source"]==mainjob
    assert mode in MODES and read(history)["jobs"][-2:]==[u,v]
    side=672 if mode=="672" else 784
    route=Route(784,11,3,11,392,"mean") if mode=="mean" else Route(side,11)
    with parent_file(history,"by.csv").open() as h:
        prior={r["product"]:r for r in csv.DictReader(h) if r["fold"]=="0" and r["arm"]==route.name}
    engine=Ordered()
    review=Review()
    assert read(geom)["engine"]["source"]==engine.meta["source"]
    out=[]
    retention=[]
    for p,(rows,refs) in sources(mainjob).items():
        assert read(extract,p+".json")==dict(ids=[r["id"] for r in rows],refs=[r["id"] for r in refs])
        model=head(config["fit"],p)
        with np.load(parent_file(extract,p+".npz")) as f:
            info,raw=audit(f,mode,side,model,p,rows[16:],prior[p],engine,review)
            if mode=="mean":
                retention.extend(overlap(f,p,raw["tiny"],raw["pos"]))
        out.extend(info)
        np.savez_compressed(OUT/(p+".npz"),**raw)
        save(p+".json",dict(ids=[r["id"] for r in rows[16:]]))
        print(mode,p,len(info),flush=True)
    table("by.csv",out)
    if retention:
        table("retained.csv",retention)
    save("summary.json",dict(source=extract,mode=mode,baseline=history,geometry=geom,engine=engine.meta,
        review=review.meta,verified=506,conditions=len(out)//6,
        scope="T16. Fit uses current T16 for cut and VH, lock uses unshifted same-family T16."))
if __name__=="__main__":
    main()
