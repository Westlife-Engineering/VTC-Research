"""S01. Separate a change in input samples from a change in token lattice.

One product, tower and final input side per Run. The two first resizes
are the original raster inputs used by M02. A second bicubic resize only
occurs in the two cross conditions. All samples use the full original frame.
"""
import sys
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P, NAMES, load
from contrast.standalone import VisualOnly
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read

TAPS=(16,20,23)
SOURCES=(392,672)
RADII=(0,1,2)


class Radii:
    """A single inner product table is shared by all support radii."""
    def __init__(self,x,side):
        g=side//28
        tile=7 if side==392 else 4
        assert g%tile==0
        self.side=side
        self.tile=tile
        self.grid=g
        n=g*g
        assert x.shape==(8,n,4,1280)
        u=F.normalize(x.float(),dim=-1)
        offsets=torch.arange(0,g,tile,device=x.device)
        def layout(radius):
            starts=(offsets[:,None]+torch.arange(-radius,tile+radius,device=x.device)).clamp(0,g-1)
            return (g*starts[:,None,:,None]+starts[None,:,None,:]).reshape(len(offsets)**2,-1)
        a=layout(0)
        self.order=a.flatten()
        self.inverse=self.order.argsort()
        b=layout(max(RADII))
        d1=abs(a[:,:,None]//g-b[:,None,:]//g)
        d2=abs(a[:,:,None]%g-b[:,None,:]%g)
        self.distance=torch.maximum(d1,d2)[:,:,None,:]
        self.keys=u.permute(1,0,2,3).index_select(0,b.flatten()).reshape(len(b),-1,1280)
        self.m=b.shape[1]
        self.far=[self.distance>r for r in RADII]

    def __call__(self,x):
        g=self.grid
        assert x.shape==(g*g,4,1280)
        y=F.normalize(x.reshape(-1,1280).float(),dim=-1)
        q=y.view(g*g,4,1280).index_select(0,self.order).reshape(len(self.keys),-1,1280)
        sims=torch.bmm(q,self.keys.transpose(1,2))
        # Max over references and all four subpatches of a candidate cell,
        # then over allowed cells. Per-query max-distance reduction is last.
        peaks=sims.view(len(q),self.tile**2,4,self.m,-1).amax(-1)
        result=[]
        for mask in self.far:
            best=peaks.masked_fill(mask,-torch.inf).amax(-1)
            result.append((1-best).amax(-1).flatten().index_select(0,self.inverse))
        return torch.stack(result)


def raster(im,source,side):
    assert im.mode=="RGB" and source in SOURCES and side in SOURCES
    crop=im.resize((source,source),Image.Resampling.BICUBIC)
    if side!=source:
        crop=crop.resize((side,side),Image.Resampling.BICUBIC)
    return crop


def encode(engine,image,side):
    assert image.size==(side,side)
    st=packed.start(engine,image,side)
    return [packed.advance(engine,st,k,tile=0 if side==392 else None).raster() for k in TAPS]


@torch.inference_mode()
def main():
    model,p,sd=sys.argv[1:4]
    side=int(sd)
    assert p in P and side in SOURCES
    root,ctrl=parents()[:2]
    base=read(root)["index"][p][sd][model]
    a,b,c,rows,h,g,maps,_=load(base)
    assert (a,b,c)==(p,side,model)
    ref=groups(p)[3]
    engine=VisualOnly(read(ctrl)["source"],model)
    banks={}
    for source in SOURCES:
        v=[encode(engine,raster(load_rgb(r),source,side),side) for r in ref]
        banks[source]=[Radii(torch.stack(group),side) for group in zip(*v,strict=True)]
        del v
    save("design.json",dict(model=model,product=p,side=side,base=base,root=root,
                            sources=SOURCES,refs=[r["id"] for r in ref],
                            axes=["query","memory","depth","radius","cell"],taps=TAPS,radii=RADII,
                            resampling="1024->first->side; bicubic from original RGB for both branches"))
    values=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(rows+h):
            expired()
            rgb=load_rgb(r)
            item=[];digests=[]
            for source in SOURCES:
                image=raster(rgb,source,side)
                digests.append(sha(image.tobytes()))
                features=encode(engine,image,side)
                z=torch.stack([torch.stack([bank(v) for bank,v in zip(banks[m],features,strict=True)])
                               for m in SOURCES])
                item.append(z)
            y=torch.stack(item).cpu().numpy()
            assert np.isfinite(y).all()
            assert y.shape==(2,2,3,3,(side//28)**2)
            j=SOURCES.index(side)
            expected=maps[i,[NAMES.index(f"b{k}") for k in TAPS]]
            assert np.array_equal(y[j,j,:,1],expected),float(abs(y[j,j,:,1]-expected).max())
            assert (np.diff(y,axis=3)<=0).all()
            values.append(y)
            log=dict(id=r["id"],role=r["role"],product=p,sha=sha(y.tobytes()),raster=digests)
            f.write(json.dumps(log)+"\n")
            f.flush()
            if i%20==0:
                print(model,p,side,i,len(rows+h))
    np.save(OUT/"maps.npy",np.stack(values))
    save("summary.json",dict(model=model,product=p,side=side,n=len(values),equal="M02 at r1 all 3 taps",
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
