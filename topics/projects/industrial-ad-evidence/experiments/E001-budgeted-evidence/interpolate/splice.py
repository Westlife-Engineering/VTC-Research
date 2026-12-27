"""I03. Exchange the visual tower suffix after block 8 or 16 without training."""
from dataclasses import replace
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.score import P,load,NAMES
from contrast.standalone import VisualOnly
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from vision import prefix

TAPS=(18,20,23)
POINTS=(8,16)


def forward(towers,image,side):
    """Reuse the two unaltered states. No interpolation or merger at the seam."""
    z={}
    px,grid=prefix.pixels(towers[0],image,side)
    for i,e in enumerate(towers):
        a=prefix.start_pixels(e,px,grid,side)
        for point in POINTS:
            prefix.advance(e,a,point)
            z[f"base.{i}.{point}"]=a.raster()
            s=replace(a)
            for depth in TAPS:
                z[f"change.{i}.{point}.{depth}"]=prefix.advance(towers[1-i],s,depth).raster()
    return z


@torch.inference_mode()
def main():
    p=sys.argv[1]
    assert p in P
    mid=parents()[0]
    proposal=read(mid,"design.json")
    assert proposal["product"]==p
    root=proposal["root"]
    source=read(proposal["i01"])["source"]
    rows,h,g,ref=groups(p)
    models=["3B","7B"]
    towers=[VisualOnly(source,t) for t in models]
    assert torch.equal(towers[0].vi.rotary_pos_emb.inv_freq,towers[1].vi.rotary_pos_emb.inv_freq)
    records=[dict(id=r["id"],role=r["role"],product=p,sha={}) for r in rows+h]
    sides=[392,672]
    for side in sides:
        expired()
        indexes=proposal["endpoints"][str(side)]
        target={}
        for i,t in enumerate(models):
            name,d,key,rr,hh,_,maps,_=load(indexes[t])
            assert (name,d,key,rr,hh)==(p,side,t,rows,h)
            for point in POINTS:
                target[f"base.{i}.{point}"]=maps[:,NAMES.index(f"b{point}")]
        original=[forward(towers,load_rgb(q),side) for q in ref]
        axes=list(original[0])
        assert len(axes)==16 and all(list(u)==axes for u in original)
        banks={}
        for name in axes:
            stack=F.normalize(torch.stack([u.pop(name) for u in original]).float(),dim=-1)
            banks[name]=BlockBank(stack,7 if side==392 else 4)
        del original,stack
        recorded=[];ratios=[]
        for j,r in enumerate(rows+h):
            expired()
            z=forward(towers,load_rgb(r),side)
            y=torch.stack([banks[k](z[k]) for k in axes]).cpu().numpy()
            lengths=torch.stack([z[k].float().norm(dim=-1).flatten() for k in axes])
            norm=(lengths/lengths.median(1,keepdim=True).values).cpu().numpy()
            for name in target:
                assert np.array_equal(y[axes.index(name)],target[name][j])
            assert np.isfinite(y).all() and np.isfinite(norm).all()
            records[j]["sha"][str(side)]=sha(y.tobytes()+norm.tobytes())
            recorded.append(y)
            ratios.append(norm)
            if j%20==0:
                print(p,side,j,len(records),torch.cuda.max_memory_allocated()/2**20)
        np.savez(OUT/f"splice{side}.npz",maps=np.stack(recorded),ratio=np.stack(ratios))
        del banks,z,target,ratios,lengths,recorded
    save("design.json",dict(product=p,mid=mid,root=root,models=models,taps=TAPS,points=POINTS,
        sides=sides,axes=axes,references=[q["id"] for q in ref],endpoints=proposal["endpoints"],
        keys="base.i.b = model i at b. change.i.j.b = model i through j then opposite tower to b.",
        verification="every item at the boundary of each seam compared with original M02 distance map"))
    with (OUT/"predictions.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r)+"\n")
    save("summary.json",dict(product=p,mid=mid,n=len(records),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             checked=8*len(records),maps=32*len(records)))


if __name__=="__main__":
    main()
