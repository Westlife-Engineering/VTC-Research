"""D55b. Repeat the phase counterexample and decouple rank 1 from the other 195 retained groups."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from continuity.cross import Pair,PATHS,N,key,masks
from fastpixels import prepare,device_rgb
from peakspace.peaks import select
from reexpand.dense import centers,head
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.timing_split import Switching,Shift,expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload
from subpatch.online import grid

OFFSET=390


def order(side,rest):
    take=masks("pairs")[rest].copy()
    assert take[0]==(rest=="A") and take[OFFSET]==(rest=="B")
    take[0]=side=="A"
    take[OFFSET]=side=="B"
    assert take.sum()==N
    return np.r_[np.flatnonzero(take),np.flatnonzero(~take)]


def program(a,b):
    return [order(i,j) for i,j in zip(a,b,strict=True)]


class Anchor(Pair):
    def __init__(self,t,a,b):
        self.order=[torch.tensor(v,device=t.device) for v in program(a,b)]
        Switching.__init__(self,t,Shift("phase",N,N))


def triplets(mode):
    for a in PATHS:
        for b in PATHS:
            yield (a,b,"AA") if mode=="anchor" else (a,a,b)


def extract(p,source,mode,info,stages,tap):
    rows,h,rest,refs=data(info["pool"],p,0)
    items=rows+h+rest
    meta=read(source,p+".json")
    for k,d in dict(ids=rows+h,refs=refs,rest=rest,observed=items).items():
        assert meta[k]==[i["id"] for i in d]
    model=head(info["fit"],p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    shared=early_values(tap,ref)
    for net in stages.values():
        net.early.copy_(shared)
    banks={r:stages[r,r].build(ref,shared)[0] for r in (PATHS if mode=="all" else ("AA",))}
    tab=grid(784)
    vals={k:[] for k in triplets(mode)}
    out={}
    with np.load(parent_file(source,p+".npz")) as f:
        ranks=f["rank"].astype(int)
        out["rank"]=ranks.astype(np.uint16)
        for row,rank in zip(items,ranks,strict=True):
            expired()
            image=device_rgb(load_rgb(row))
            for (a,b),net in stages.items():
                z,h3,v=upload(net,image)
                want=np.concatenate([expected(rank[ix],N) for ix in program(a,b)])
                np.testing.assert_array_equal(v.cpu().numpy(),want)
                u=F.normalize(z.float().view(-1,384),dim=-1)
                for r,bank in banks.items():
                    raw=bank.whole(u)
                    s,_,i=bank.choose(raw,"far32")
                    ix=tab[1].index_select(0,i)
                    t=F.normalize(h3.view(-1,384).index_select(0,ix).float(),dim=1).half()
                    near=raw[tab[1][tab[0][i]]]
                    vals[a,b,r].append((float(s),i.cpu().numpy(),near.cpu().numpy(),t.cpu().numpy(),
                                         raster(raw,56).cpu().numpy()))
        for (a,b,r),d in vals.items():
            arm=".".join((a,b,r))
            s,ix,near,t,m=map(np.stack,zip(*d,strict=True))
            assert np.isfinite(m).all() and s[:16].std()>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            locate=select(m,56,"far32")
            np.testing.assert_array_equal(locate.positions,ix)
            np.testing.assert_array_equal(locate.score,s)
            point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            for k,v in dict(s=s,ix=ix,near=near,third=t,point=point,map=m).items():
                if a==b and k!="map":
                    np.testing.assert_array_equal(f[key("pairs",a,r)+"."+k],v)
                out[arm+"."+k]=v
    np.savez(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(items),len(vals),flush=True)
    return dict(product=p,items=len(items),arms=len(vals),regressed=sum(k[0]==k[1] for k in vals)*len(items))


@torch.inference_mode()
def main():
    source=parents()[0]
    info=read(source)
    mode=sys.argv[1]
    assert mode in ("all","anchor") and info["rep"]=="phase" and info["fold"]==0
    prepare(784)
    net=Small(info["asset"])
    tap=Tap(net,3)
    stages={(a,b):Anchor(net,a,b) for a,b in dict.fromkeys((i,j) for i,j,r in triplets(mode))}
    by=[extract(p,source,mode,info,stages,tap) for p in P]
    table("by.csv",by)
    save("summary.json",dict(source=source,mode=mode,offset=OFFSET,rep="phase",fold=0,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,design="rank1+rank391 assignment, remaining path, reference"))
if __name__=="__main__":
    main()
