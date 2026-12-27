"""Z01. Build two monotone coordinates using only eight references per product."""
import time
import numpy as np
from PIL import Image
from common import PRODUCTS,EXPAND,expired,product_rows,save,sha
from roles.data import load_rgb
from scorecard import table
from warp.raster import inverse,cells,Resample,SIDE

P=PRODUCTS+EXPAND
ARMS=("uniform","texture","stable","opposite","foreign","center")


def refs(p):
    return product_rows(p,"extra",roles=("extra",))["extra"]


def density(signal):
    kernel=np.exp(-.5*(np.arange(-36,37)/12.)**2)
    smooth=np.convolve(np.pad(signal,36,mode="reflect"),kernel/kernel.sum(),mode="valid")
    v=np.clip(smooth,*np.quantile(smooth,[.1,.9]))
    v-=v.mean()
    return 1+.4*v/max(abs(v).max(),1e-10)


def build(images):
    assert len(images)==8
    v=np.stack([np.asarray(im.convert("L"),float).reshape(256,4,256,4).mean((1,3)) for im in images])
    a,b=np.gradient(v,axis=(1,2))
    detail=np.median(np.log1p(np.hypot(a,b)),axis=0)
    mad=np.median(abs(v-np.median(v,axis=0)),axis=0)
    stable=detail/(1+mad/8.)
    mid=1-((np.arange(256)+.5)/128-1)**2
    g={name:np.stack([density(x.mean(i)) for i in (1,0)]) for name,x in (("texture",detail),("stable",stable))}
    g["center"]=np.stack([density(mid)]*2)
    g["opposite"]=2-g["stable"]
    g["uniform"]=np.ones((2,256))
    return g


def check(source):
    default=Resample(np.ones((2,256)))
    rng=np.random.default_rng(412)
    rows=[]
    for case in range(11):
        x=rng.integers(0,256,(1024,1024,3),dtype=np.uint8)
        if case<3:
            x[:]=(0,129,255)[case]
        im=Image.fromarray(x)
        y=default(im)
        expected=im.resize((SIDE,SIDE),Image.Resampling.BICUBIC)
        err=np.abs(np.asarray(y,dtype=int)-np.asarray(expected,dtype=int))
        assert not err.any(),(case,err.max(),np.count_nonzero(err))
        if case<3:
            for g in source.values():
                assert Resample(g)(im).tobytes()==y.tobytes()
        rows.append(dict(index=case,sha=sha(y.tobytes())))
    return rows


def main():
    grids,ids,build_cost={}, {}, {}
    for p in P:
        files=refs(p)
        images=[load_rgb(r) for r in files]
        ids[p]=[r["id"] for r in files]
        st=time.perf_counter()
        grids[p]=build(images)
        build_cost[p]=1e3*(time.perf_counter()-st)
    for i,p in enumerate(P):
        grids[p]["foreign"]=grids[P[(i+1)%6]]["stable"]
    tests=check(grids[P[0]])
    products=[]
    checks={}
    for p in P:
        expired()
        images=[load_rgb(r) for r in refs(p)]
        checks[p]={}
        for k in ARMS:
            g=grids[p][k]
            bounds,area=cells(g)
            f=Resample(g)
            for d in g:
                points=np.arange(4097)/4096
                src=inverse(d,points)
                orig=np.interp(src,np.arange(257)/256,np.r_[0,np.cumsum(d)/256])
                assert src[0]==0 and src[-1]==1 and np.diff(src).min()>0
                assert abs(orig-points).max()<1e-12
            vals=[f(im) for im in images]
            if k=="uniform":
                assert all(v.tobytes()==im.resize((SIDE,SIDE),Image.Resampling.BICUBIC).tobytes() for v,im in zip(vals,images))
            checks[p][k]=[sha(v.tobytes()) for v in vals]
            row=dict(product=p,arm=k,donor=P[(P.index(p)+1)%6] if k=="foreign" else p,
                     min_area=area.min(),max_area=area.max(),min_axis=g.min(),max_axis=g.max(),
                     displacement_px=1024*abs(bounds-np.arange(15)/14).max(),
                     max_pixels_horizontal=int(f.x[:,1].max()),max_pixels_vertical=int(f.y[:,1].max()))
            products.append(row)
            print(p,k,row["min_area"],row["max_area"],row["displacement_px"])
    table("geometry.csv",products)
    save("grid.json",{p:{k:d.tolist() for k,d in v.items()} for p,v in grids.items()})
    save("summary.json",dict(products=P,arms=ARMS,side=SIDE,refs=ids,checks=checks,tests=tests,
                             construct_ms=build_cost,method="axis-marginal clipped densities 0.6-1.4"))


if __name__=="__main__":
    main()
