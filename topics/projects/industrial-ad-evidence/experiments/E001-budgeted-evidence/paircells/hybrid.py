"""D79c. Stitch distances by query region and bank. First support only."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from paircells.coupling import PairStage,Group
from reexpand.dense import head,centers
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import early_values
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


def piece(p,first,cfg,tap,stages):
    rows,h,rest,refs=data(cfg["pool"],p,0)
    items=rows+h+rest
    meta=read(first,p+".json")
    ids=lambda v:[r["id"] for r in v]
    assert meta==dict(ids=ids(rows+h),rest=ids(rest),refs=ids(refs),observed=ids(items))
    model=head(cfg["fit"],p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    early=early_values(tap,ref)
    banks=[s.build(ref,early) for s in stages]
    tab=grid(784)
    out={}
    values=[[] for i in range(16)]
    maps=[]
    regions=[]
    with np.load(parent_file(first,p+".npz")) as f:
        for bank,support in banks:
            np.testing.assert_array_equal(f["support"],support.cpu().numpy())
        for r in items:
            expired()
            rgb=device_rgb(load_rgb(r))
            (x,t,r0),(y,t1,r1)=(upload(s,rgb) for s in stages)
            assert torch.equal(r0,r1) and torch.equal(t,t1)
            inv=r0.argsort()
            region=((inv>=98).long()+(inv>=392).long()).repeat_interleave(4)
            regions.append(region.cpu().numpy().astype("u1"))
            qs=[F.normalize(z.float().view(-1,384),dim=-1) for z in (x,y)]
            raw=torch.stack([torch.stack([bank.whole(q) for q in qs]) for bank,_ in banks])
            maps.append(raw.cpu().numpy())
            for j in range(16):
                bank=banks[j>>3][0]
                v=raw[j>>3]
                d=torch.where(((region.new_full(region.shape,j)>>region)&1).bool(),v[1],v[0])
                score,_,pair=bank.choose(d,"far32")
                pos=tab[1].index_select(0,pair)
                third=F.normalize(t.view(-1,384).index_select(0,pos).float(),dim=1).half()
                near=d[tab[1][tab[0][pair]]]
                values[j].append((float(score),pair.cpu().numpy(),near.cpu().numpy(),third.cpu().numpy()))
        for i,seq in enumerate(values):
            s,ix,near,t=map(np.stack,zip(*seq,strict=True))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            for k,v in dict(s=s,ix=ix,point=pt,third=t,near=near).items():
                if i in (0,15):
                    old="k196."+("repeat" if i==0 else "same")
                    np.testing.assert_array_equal(v,f[old+"."+k])
                out[f"{i}.{k}"]=v
    out.update(maps=np.stack(maps),region=np.stack(regions))
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(items),flush=True)
    return dict(product=p,items=len(items),matched=len(items)*2)


@torch.inference_mode()
def main():
    first=parents()[0]
    prev=read(first)
    assert prev["fold"]==0 and not prev["probe"]
    cfg=read(prev["job"])
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    stages=[PairStage(t,Group(196,k)) for k in ("repeat","same")]
    record=[piece(p,first,cfg,tap,stages) for p in P]
    table("checks.csv",record)
    save("summary.json",dict(job=first,items=sum(r["items"] for r in record),
        arms=16,fit=cfg["fit"],peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
