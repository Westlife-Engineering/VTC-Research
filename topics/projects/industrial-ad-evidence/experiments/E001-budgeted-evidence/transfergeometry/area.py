"""DINO38b. Matched area, side effects at boundaries, mask-aligned and fixed-light controls."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import expired,parent_file,save,OUT
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import parents,read,table
from transfergeometry.rectangle import Rectangle
from transfergeometry.masks import ends
from vten.maskaudit import masks
from vten.geometry import budgets
NAMES=("pixels","same_pixels","cap1","cap2","raw_count","raw_hits","scale","clip","separated","align")
AREAS=("512","2048","8192","fixed")
SHAPES=("circle","axis","orth")
GEOMS=("native","square")

def compute(pair,n,h,w,targets,axis,square,engine,K):
    sy,sx=(np.sqrt(w/h),np.sqrt(h/w)) if square else (1.,1.)
    yy,xx=np.divmod(pair,n)
    p=(np.stack([yy,xx],1)+.5)*[h/n,w/n]
    u=p[1]-p[0]
    orient=0 if axis is None else abs((u/np.linalg.norm(u))@axis)
    v=u*[sy,sx]
    dist=np.linalg.norm(v)
    v/=dist
    near=np.minimum(p,[h,w]-p)*[sy,sx]
    r=np.sqrt(K/(2*np.pi))
    panels=[]
    for mode in range(3):
        count=int(K.max()+max(1800,K.max()//12))
        ids,radius=engine(h,w,n,pair,square,mode,count)
        nominal=np.searchsorted(radius,r*r,side="right")
        assert nominal.max()<count
        if mode==0:
            extent=np.ones(2)
        else:
            uv=v if mode==1 else v[::-1]
            extent=np.sqrt(.5+1.5*uv**2)
        clip=(near.min(0)[None,:]<r[:,None]*extent).any(1)
        hits=targets[ids]
        tally=np.cumsum(hits,axis=0,dtype=np.int32)
        data=np.column_stack((tally[K-1],nominal,tally[nominal-1,0],np.sqrt(radius[K-1])/r,
            clip,dist>2*r,np.full(len(r),orient)))
        assert nominal.min()>0 and data.shape==(len(K),len(NAMES))
        panels.append(data)
    return np.stack(panels)

def evaluate(p):
    manifest,job,check,previous=parents()[:4]
    assert manifest==V03 and read(job)["manifest"]==read(previous)["manifest"]==LOCK
    info=read(job)
    _,rows=samples(p)
    dev=rows[16:]
    (h,w),={(r["height"],r["width"]) for r in dev}
    K=np.array([*budgets(h,w),2048])
    positive=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)
    regular={r["group"]:masks(r) for r in dev if r["label"] and r["source_lighting"]=="regular"}
    positions=[];flags=[]
    for low,high in info["scales"]:
        with np.load(parent_file(job,f"{p}.{low}.npz")) as z:
            assert list(z["ids"])==[r["id"] for r in rows]
            positions.append(np.stack([z[v][:,16:] for v in info["views"]]))
            flags.append(np.stack([z[k][16:] for k in ("flag","need","fixed")]))
    allpos=np.array(positions)
    area=np.zeros((len(dev),2,3,3,2,3,4,len(NAMES)),float)
    spans=np.zeros((len(dev),6),float)
    engine=Rectangle()
    inputs=np.zeros((h*w,4),np.uint8)
    for i in np.flatnonzero(positive):
        expired()
        r=dev[i]
        original=regular[r["group"]]
        ids=masks(r)
        caps,axis,aspect=ends(ids,h,w)
        values=[ids,original,*caps]
        spans[i]=[len(ids),len(original),*(list(map(len,caps)) or [0,0]),int(axis is not None),aspect]
        for col,a in enumerate(values): inputs[a,col]=1
        cache={}
        for s,(low,high) in enumerate(info["scales"]):
            for j,v in enumerate(info["views"]):
                n=(low if not j else high)//14*info["sub"]
                for t in range(3):
                    pair=allpos[s,j,t,i]
                    assert pair[0]!=pair[1]
                    for g in (0,1):
                        ix=(n,*sorted(pair),g)
                        if ix not in cache:
                            cache[ix]=compute(pair,n,h,w,inputs,axis,g,engine,K)
                        area[i,s,j,t,g]=cache[ix]
        for col,a in enumerate(values): inputs[a,col]=0
        if i%50==0: print(p,i,flush=True)
    with np.load(parent_file(previous,p+".npz")) as z:
        np.testing.assert_array_equal(z["idx"],np.flatnonzero(tiny))
        # AD2 archive: geometry, scale, tiny case, head, budget.
        a=area[tiny,:,0,:2,:,0,:3,0].transpose(3,1,0,2,4)
        np.testing.assert_array_equal(a,z["cover"][:,:,:,:2])
    prior=read(previous)["original"]
    with np.load(parent_file(prior,p+".npz")) as z:
        a=area[positive,:,:,0,:,0,:3,0].transpose(3,1,0,2,4)
        old=z["cover"][:,:,positive]
        baseline=np.stack([old[:,:,:,read(prior)["outputs"].index(v)] for v in info["views"]],axis=3)
        np.testing.assert_array_equal(a,baseline)
    np.savez_compressed(OUT/(p+".npz"),area=area,meta=spans,flags=np.array(flags),K=K,
        ids=[r["id"] for r in dev],groups=[r["group"] for r in dev],lights=[r["source_lighting"] for r in dev],
        y=positive,tiny=tiny)
    return dict(product=p,h=h,w=w,frames=len(dev),positive=positive.sum(),tiny=tiny.sum(),long=(spans[:,2]>0).sum(),
        **dict(zip(AREAS,K)),regression=a.size,mismatches=0)

def main():
    manifest,job,check,previous=parents()[:4]
    compiler=Rectangle(True)
    assert compiler.meta["source"]==read(check)["compiler"]["source"]
    with ProcessPoolExecutor(max_workers=4) as procs:
        records=list(procs.map(evaluate,CATS))
    table("checks.csv",records)
    save("summary.json",dict(compiler=compiler.meta,job=job,manifest=LOCK,crosscheck=check,previous=previous,
        metrics=NAMES,areas=AREAS,shapes=SHAPES,geometry=GEOMS,products=CATS,
        order="frame, scale, view, head, geometry, mode, budget, metric. flags = scale, [alert,need,fixed], frame"))
if __name__=="__main__":
    main()
