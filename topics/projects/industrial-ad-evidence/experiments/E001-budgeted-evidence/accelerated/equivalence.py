"""T4d. Untimed audit from freshly resized pixels to every queried FP32 patch."""
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F

from common import OUT,save,expired
from contrast.runtime import Paths,plans,spec
from contrast.score import P,load,NAMES
from evidence.verify import groups
from engine import tensor_hash
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from vision import prefix
from accelerated.audit import models,layouts,sources,groups_for
from accelerated.static import Runtime,lookup


def patch_reference(b,z):
    # Reduce the 8*4 candidates before masking the 3x3 support. Independent
    # of the joint reduction used by BlockBank and the accelerated runtime.
    n,q,d=b.shape
    tiles=len(b.keys)
    y=F.normalize(z.float(),dim=-1).index_select(0,b.order).reshape(tiles,-1,d)
    sims=torch.bmm(y,b.keys.transpose(1,2))
    best=sims.view(tiles,b.tile**2,q,(b.tile+2)**2,32).amax(-1)
    return 1-best.masked_fill_(b.far.squeeze(-1),-torch.inf).amax(-1)


def inspect(p,idx,root,e,fast,limit,stream):
    r=Paths(e,p,idx,read(root,p+".json"))
    replay=Runtime(fast,r.banks,r.norm,r.cut)
    replay.capture(list(plans()),load_rgb(groups(p)[3][0]))
    assert len(replay.captures)==11
    known={}
    for (model,side),layout in fast.items():
        _,_,_,rs,hs,_,maps,_=load(idx[p][str(side)][model])
        known[model,side]={row["id"]:z for row,z in zip(rs+hs,maps,strict=True)}
    checks=0
    peak=0.
    raw_count=0
    for j,row in enumerate(r.rows[:limit]):
        expired()
        image=load_rgb(row)
        record=dict(product=p,id=row["id"],inputs=[],stages=[])
        for pair,layout in fast.items():
            model,side=pair
            engine=e[model]
            px,grid=prefix.pixels(engine,image,side)
            original=packed.geometry(engine,px,grid,side,check=True)
            state=layout.begin(image)
            assert torch.equal(px,layout.pixels())
            assert torch.equal(original.x,state.x)
            assert torch.equal(original.inverse,state.inverse)
            assert torch.equal(original.full,state.full) and torch.equal(original.window,state.window)
            assert all(torch.equal(a,b) for a,b in zip(original.rotary,state.rotary,strict=True))
            record["inputs"].append(dict(model=model,side=side,px=tensor_hash(px),patch=tensor_hash(state.x)))
            available=set()
            for key in groups_for(r,pair):
                depth=spec(key)[2]
                image_cells=known[pair][row["id"]][NAMES.index("b"+str(depth))]
                layout.advance(state,depth)
                packed.advance(engine,original,depth,tile=layout.tile)
                assert torch.equal(original.x,state.x)
                base=original.raster()
                bank=r.banks[key]
                truth=patch_reference(bank,base)
                baked=bank(base)
                assert np.array_equal(image_cells,baked.cpu().numpy())
                current,cell=lookup(bank,state.raster())
                assert torch.equal(truth,current) and torch.equal(baked,cell)
                entry=dict(key=key,feature=tensor_hash(state.x),maps=tensor_hash(cell),patch=tensor_hash(truth),sources=[])
                for prior,target in replay.captures:
                    if target!=key:
                        continue
                    # Every prefix is executed on this image before its suffix;
                    # each capture owns its retained outputs until the next replay.
                    assert prior is None or prior in available
                    out,z=replay.stage(image,key,prior)
                    assert torch.equal(out.hidden,original.x) and torch.equal(out.cells,baked)
                    assert torch.equal(out.raw,truth)
                    err=r.verify(row,(key,None,"fixed"),z,False)
                    peak=max(peak,err)
                    checks+=1
                    raw_count+=truth.numel()
                    entry["sources"].append(prior)
                    available.add(key)
                record["stages"].append(entry)
        assert len(record["stages"])==8
        print(json.dumps(record,allow_nan=False),file=stream,flush=True)
        if j%20==0:
            print(p,j,len(r.rows),checks)
    n=len(r.rows[:limit])
    assert checks==11*n
    return dict(product=p,n=n,pixels=3*n,hidden=8*n,patch_values=raw_count,
                captures=checks,max_err=peak,graphs=replay.build)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("products",nargs="+",choices=P)
    ap.add_argument("--limit",type=int,default=None)
    args=ap.parse_args()
    root,ctrl,*prior=parents()
    idx=sources(root)
    e=models(ctrl)
    fast=layouts(e)
    with (OUT/"checks.jsonl").open("x") as f:
        rows=[inspect(p,idx,root,e,fast,args.limit,f) for p in args.products]
    save("summary.json",dict(products=rows,n=sum(x["n"] for x in rows),limit=args.limit,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
