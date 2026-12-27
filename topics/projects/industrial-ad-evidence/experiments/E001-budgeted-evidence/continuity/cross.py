"""D55a. Hold marginal locations fixed in B4..7 and B8..11 by crossing assignments."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.dense import centers,head
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.timing_split import Switching,Shift,expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid

N=196
SETS=("strata","pairs","core")
PATHS=("AA","AB","BA","BB")


def masks(mode):
    x=np.arange(784)
    if mode=="strata":
        return dict(A=x<N,B=(x>=N)&(x<2*N))
    assert mode in SETS
    c=98 if mode=="core" else 0
    sel=(x>=c)&(x<2*N-c)
    outside=(x-c)%4
    a=(x<c)|(sel&((outside==0)|(outside==3)))
    b=(x<c)|(sel&~a)
    assert a.sum()==b.sum()==N and (a&b).sum()==c and x[a].sum()==x[b].sum()
    return dict(A=a,B=b)


def orders(mode):
    return {k:np.r_[np.flatnonzero(v),np.flatnonzero(~v)] for k,v in masks(mode).items()}


class Pair(Switching):
    def __init__(self,t,rep,mode,path):
        self.order=[torch.tensor(orders(mode)[side],device=t.device) for side in path]
        super().__init__(t,Shift(rep,N,N))

    def compress(self,x,h):
        z=torch.bmm(F.normalize(h.float(),dim=-1),self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        alpha=(1-z.amax((2,3))).amax(1)
        rank=alpha.argsort(stable=True,descending=True)
        a,i=self.subsequence(x,3,7,self.layout,rank.index_select(0,self.order[0]),N)
        b,j=self.subsequence(a,7,11,self.last,rank.index_select(0,self.order[1]),N)
        return b,torch.cat((i,j))


def key(mode,q,r):
    return mode+"."+q+"."+r


def verify(rank,mode,path):
    return np.concatenate([expected(rank[orders(mode)[s]],N) for s in path])


def extract(p,source,info,stages,tap):
    rows,h,rest,refs=data(info["pool"],p,0)
    items=rows+h+rest
    meta=read(source,p+".json")
    for k,d in dict(ids=rows+h,refs=refs,rest=rest,observed=items).items():
        assert meta[k]==[i["id"] for i in d]
    model=head(info["fit"],p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    shared=early_values(tap,ref)
    banks={k:s.build(ref,shared) for k,s in stages.items()}
    tab=grid(784)
    values={key(m,q,r):[] for m in SETS for q in PATHS for r in PATHS}
    ref_order=[]
    for i in range(8):
        f=shared[:,4*i:4*i+4,:].contiguous()
        z=torch.bmm(f,shared.transpose(1,2)).view(784,4,8,4)
        z[:,:,i]=-torch.inf
        rank=np.argsort(-(1-z.amax((2,3))).amax(1).cpu().numpy(),kind="stable")
        ref_order.append(rank)
        for (m,r),(_,v) in banks.items():
            np.testing.assert_array_equal(verify(rank,m,r),v[i].cpu().numpy())
    out={"reference_rank":np.stack(ref_order).astype(np.uint16)}
    with np.load(parent_file(source,p+".npz")) as f:
        aligned=f["aligned"]
        for row,priority in zip(items,aligned,strict=True):
            expired()
            image=device_rgb(load_rgb(row))
            rank=np.argsort(-priority,kind="stable")
            for (m,q),net in stages.items():
                z,h3,v=upload(net,image)
                np.testing.assert_array_equal(v.cpu().numpy(),verify(rank,m,q))
                if m==SETS[0] and q=="AA":
                    b=F.normalize(h3.float(),dim=-1)
                    now=(1-torch.bmm(b,shared.transpose(1,2)).amax(2)).amax(1)
                    np.testing.assert_array_equal(now.cpu().numpy(),priority)
                for r in PATHS:
                    values[key(m,q,r)].append(observe(z,h3,banks[m,r][0],tab))
        out["rank"]=np.argsort(-aligned,kind="stable").astype(np.uint16)
        for arm,d in values.items():
            m,q,r=arm.split(".")
            s,ix,near,t=map(np.stack,zip(*d,strict=True))
            assert np.isfinite(s).all() and s[:16].std()>1.e-8
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            fields=dict(s=s,ix=ix,near=near,third=t,point=point)
            if m=="strata" and q==r and q in ("AA","AB"):
                name=Shift(info["rep"],N,N,"nested" if q=="AA" else "disjoint").arm
                for k,v in list(fields.items())+[("support",banks[m,r][1].cpu().numpy())]:
                    np.testing.assert_array_equal(f[name+"."+k],v)
            for k,v in fields.items():
                out[arm+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",meta)
    print(p,len(items),len(values),flush=True)
    return dict(product=p,items=len(items),arms=len(values),retained_checked=12*(len(items)+8),regressed=2*len(items))


@torch.inference_mode()
def main():
    source=parents()[0]
    info=read(source)
    rep=info["rep"]
    assert info["fold"]==0 and not info["probe"] and rep in ("mean","phase")
    prepare(784)
    net=Small(info["asset"])
    tap=Tap(net,3)
    stages={(m,q):Pair(net,rep,m,q) for m in SETS for q in PATHS}
    by=[extract(p,source,info,stages,tap) for p in P]
    table("by.csv",by)
    save("summary.json",dict(source=source,rep=rep,fold=0,pool=info["pool"],fit=info["fit"],asset=info["asset"],
        peak_mib=torch.cuda.max_memory_allocated()/2**20,control=info["source"],modes=SETS,paths=PATHS,
        n=N,design="First path is query, second is reference. B3 fixed rank, 196 groups kept per interval."))
if __name__=="__main__":
    main()
