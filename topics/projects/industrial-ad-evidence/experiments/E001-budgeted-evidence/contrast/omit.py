"""H07. Counterfactual omission of only the high-norm subpatches from matching.

Evaluate on a complete, frozen prefix. Vectorized masked dot products here
audit quality. They do not implement a wall-clock optimization.
"""
import sys
import json
import torch
import numpy as np
import torch.nn.functional as F
from common import OUT, expired, save, sha
from contrast.score import P,NAMES,DEPTHS,load,outliers
from contrast.standalone import VisualOnly
from evidence.verify import groups
from kernels import packed
from scorecard import parents,read
from roles.data import load_rgb
from synth.blocked import BlockBank

ARMS=["base","high.query","high.ref","high.both","other.query","other.ref","other.both"]


def flag(x,uid):
    v=x.float().norm(dim=-1)
    high=v>10*v.median()
    n=int(high.sum())
    order=np.flatnonzero(~high.cpu().numpy().reshape(-1))
    rng=np.random.default_rng(int(sha(("H07/"+uid).encode())[:12],16))
    assert n<len(order)
    other=torch.zeros_like(high).view(-1)
    other[torch.tensor(rng.choice(order,n,replace=False),device=x.device)]=True
    return torch.stack([high,other.reshape_as(high)])


def build(e,im,side):
    st=packed.start(e,im,side)
    return packed.advance(e,st,20,tile=0 if side==392 else None).raster()


class Omit:
    def __init__(self,x,flags,side):
        tile=7 if side==392 else 4
        self.bank=BlockBank(F.normalize(torch.stack(x).float(),dim=-1),tile)
        masks=torch.stack(flags)
        self.block=[]
        for j in range(2):
            z=BlockBank(masks[:,j].float().unsqueeze(-1),tile).keys
            mask=z[...,0].bool()
            assert mask.shape==self.bank.keys.shape[:2]
            self.block.append(mask)

    def __call__(self,x,flags):
        u=self.bank
        n,q,d=u.shape
        unit=F.normalize(x.float().reshape(-1,d),dim=-1)
        y=unit.view(n,q,d).index_select(0,u.order).reshape(len(u.keys),-1,d)
        values=torch.bmm(y,u.keys.transpose(1,2))
        dots=values.view(len(y),u.tile**2,q,(u.tile+2)**2,-1)
        dots.masked_fill_(u.far,-torch.inf)
        def score(mask):
            if mask is None:
                v=dots
            else:
                v=dots.masked_fill(mask.reshape(len(y),1,1,(u.tile+2)**2,-1),-torch.inf)
            return (1-v.amax((-2,-1))).reshape(n,q).index_select(0,u.inverse)
        raw=score(None)
        heats=[raw.amax(-1)]
        for drop,keys in zip(flags,self.block,strict=True):
            alt=score(keys)
            heats += [raw.masked_fill(drop,-1.).amax(-1),alt.amax(-1),alt.masked_fill(drop,-1.).amax(-1)]
        return torch.stack(heats)


@torch.inference_mode()
def main():
    size=sys.argv[1]
    side=int(sys.argv[2])
    products=sys.argv[3:]
    assert set(products)<=set(P)
    root,ctrl=parents()[:2]
    idx=read(root)["index"]
    e=VisualOnly(read(ctrl)["source"],size)
    stats={}
    save("design.json",dict(model=size,side=side,products=products,arms=ARMS,depth=20,
                            source=root,threshold="10x lower median of the current image",
                            empty="a cell with no available subpatch gets -1",timing=False))
    with (OUT/"predictions.jsonl").open("x") as f:
        for p in products:
            a,b,c,rows,h,g,base,mags=load(idx[p][str(side)][size])
            assert (a,b,c)==(p,side,size)
            ref=groups(p)[3]
            v=[build(e,load_rgb(r),side) for r in ref]
            ref_flags=[flag(x,r["id"]) for x,r in zip(v,ref,strict=True)]
            bank=Omit(v,ref_flags,side)
            heat=[]; counts=[]
            high=outliers(mags[:,DEPTHS.index(20)])[0]
            for i,r in enumerate(rows+h):
                expired()
                x=build(e,load_rgb(r),side)
                flags=flag(x,r["id"])
                maps=bank(x,flags).cpu().numpy()
                assert np.array_equal(flags[0].cpu().numpy().ravel(),high[i])
                assert np.isfinite(maps).all()
                assert np.array_equal(maps[0],base[i,NAMES.index("b20")])
                assert (maps[1]<=maps[0]).all() and (maps[2]>=maps[0]).all()
                heat.append(maps)
                cnt=int(flags[0].sum())
                counts.append(cnt)
                rec=dict(id=r["id"],role=r["role"],product=p,n=cnt,sha=sha(maps.tobytes()))
                f.write(json.dumps(rec)+"\n")
                if i%30==0:
                    f.flush()
                    print(p,size,side,i,len(rows+h))
            np.save(OUT/f"{p}.npy",np.stack(heat))
            stats[p]=dict(ids=[r["id"] for r in ref],reference_rate=float(torch.stack(ref_flags)[:,0].float().mean()),
                          n=len(heat),queries=float(np.mean(counts)/high.shape[1]))
            del bank,heat,v
    save("summary.json",dict(model=size,side=side,depth=20,stats=stats,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
