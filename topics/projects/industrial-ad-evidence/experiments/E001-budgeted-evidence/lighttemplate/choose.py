"""D60f2a. Blind-to-mask placement on all development frames; orientations are exploratory."""
import time
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from crossdata.records import V03,LOCK,samples
from lighttemplate.axes import H,W,P,SHAPES
from lighttemplate.limits import maps
from lighttemplate.shape_score import K
from roles.data import load_rgb
from scorecard import parents,read,table

LAY={"v":(44,3),"h":(3,44),"s11":(11,11),"s6":(6,6)}
N=H*W//132

def stats(image):
    y=np.asarray(image.convert("L"),dtype=np.int16)
    assert y.shape==(H,W)
    yp=np.pad(y,((3,3),(0,0)),mode="reflect")
    xp=np.pad(y,((0,0),(3,3)),mode="reflect")
    dx=np.abs(2*y-xp[:,:-6]-xp[:,6:])
    dy=np.abs(2*y-yp[:-6]-yp[6:])
    out={}
    for key,(h,w) in LAY.items():
        def block(a):
            return a.reshape(H//h,h,W//w,w).mean((1,3)).ravel()
        if key=="v":
            out["v"]=block(dx);out["vCross"]=block(dy)
        elif key=="h":
            out["h"]=block(dy);out["hCross"]=block(dx)
        else:
            out[key]=block(dx+dy)*.5
    return out

def grid(key):
    return key.split("Cross")[0]

def fit(frames):
    result={};records=[]
    for key in frames[0]:
        h,w=LAY[grid(key)]
        a=np.stack([f[key] for f in frames])
        assert len(a)==16
        med=np.median(a,axis=0)
        mad=np.median(np.abs(a-med),axis=0)
        floor=max(float(np.median(mad)),1./(h*w))
        result[key]=med,mad+floor
        records.append(dict(method=key,h=h,w=w,n=a.shape[1],mean=a.mean(),floor=floor))
    return result,records

def late(field,shape,layout):
    """Bilinear on heatmap patch centres, clipped at image edges."""
    h,w=shape
    ph,pw=layout
    def axis(g,n):
        a=((np.arange(n)+.5)*g/n-.5).clip(0,g-1)
        b=np.floor(a).astype(int)
        return b,np.minimum(b+1,g-1),a-b
    y,Y,fy=axis(h,H//ph)
    x,X,fx=axis(w,W//pw)
    z=field.reshape(h,w).astype(float)
    v=z[:,x]*(1-fx)+z[:,X]*fx
    return (v[y]*(1-fy[:,None])+v[Y]*fy[:,None]).ravel()

def balanced(orders):
    assert all(len(v)==N for v in orders)
    taken=np.zeros((H,W),bool)
    result=[];step=[0,0]
    for i in range(66):
        j=i%2
        h,w=LAY[("v","h")[j]]
        while True:
            pos=orders[j][step[j]]
            step[j]+=1
            y,x=divmod(pos,W//w)
            block=taken[h*y:h*(y+1),w*x:w*(x+1)]
            if not block.any():
                block[:]=True
                result.append(pos+j*N)
                break
    assert taken.sum()==K
    return np.array(result)

def main():
    v03,job,geo,c2,d1,f1=parents()[:6]
    assert v03==V03 and read(d1)["geo"]==geo and read(d1)["source"]==job and read(d1)["c2"]==c2
    assert all(read(r)["manifest"]==LOCK for r in (job,geo,c2,d1,f1))
    refs,rows=samples(P)
    assert read(d1)["ids"]==[r["id"] for r in rows] and read(d1)["refs"]==[r["id"] for r in refs]
    raw=maps(P,job,c2,d1,True)
    calibration,summary=fit([stats(load_rgb(r)) for r in rows[:16]])
    table("floors.csv",summary)
    data=defaultdict(list)
    elapsed=[]
    for i,r in enumerate(rows[16:]):
        expired()
        im=load_rgb(r)
        start=time.perf_counter()
        z=stats(im)
        norm={key:(x-calibration[key][0])/calibration[key][1] for key,x in z.items()}
        a=time.perf_counter()
        for m,source in (("raw",z),("norm",norm)):
            orders={}
            for key,u in source.items():
                assert np.isfinite(u).all()
                h,w=LAY[grid(key)]
                ix=np.argsort(-u,kind="stable")
                orders[key]=ix
                data[m+"."+key].append(ix[:K//(h*w)].copy())
            data[m+".both"].append(balanced((orders["v"],orders["h"])))
        b=time.perf_counter()
        for (view,arm),field in raw.items():
            for name,(h,w) in LAY.items():
                values=late(field["field"][i+16],SHAPES[view],(h,w))
                ix=np.argsort(-values,kind="stable")
                count=K//(h*w)
                tag=name+"."+view+"."+arm
                data["late."+tag].append(ix[:count].copy())
                # Within a fixed top decile of coarse scores; ties then raster.
                pool=np.sort(ix[:len(ix)//10])
                select=pool[np.argsort(-norm[name][pool],kind="stable")[:count]]
                assert len(select)==count
                data["inside."+tag].append(select)
        elapsed.append([a-start,b-a,time.perf_counter()-b])
        if i%40==0:
            print(i,flush=True)
    np.savez_compressed(OUT/"choices.npz",**{k:np.stack(v).astype(np.int32) for k,v in data.items()})
    save("summary.json",dict(manifest=LOCK,source=job,c2=c2,d1=d1,f1=f1,geo=geo,
        frames=len(rows)-16,ids=[r["id"] for r in rows[16:]],choices=len(data),
        median_ms=(1000*np.median(elapsed,axis=0)).tolist(),
        phases=["RGB to all local scores","all raw/norm rankings with both","all heatmaps plus conditional choices"]))

if __name__=="__main__":
    main()
