"""DINO67c. Cross the timing of query-state and key/value detail."""
import sys
from dataclasses import dataclass
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from reexpand.context_width import Width,asymmetric,context
from reexpand.propose import Tap
from reexpand.stage import Route,Stage
from reexpand.streamline import contract,extract,restore,switch
from scorecard import parents,read,table
from smalltower.encoder import Small

L=98
H=294
LEVEL={"L":L,"H":H,"R":H}
BOTH=("LL","HH","HL","LH")
REPEAT=("RL","LR","RR")


@dataclass(frozen=True)
class Time:
    q:str
    k:str
    side=784
    begin=3

    def __post_init__(self):
        assert self.q in BOTH and self.k in BOTH+REPEAT

    @property
    def name(self):
        return f"Q{self.q}.K{self.k}"

    @staticmethod
    def work(spec):
        return 3*3136+4*sum(784+3*LEVEL[b] for b in spec)

    @property
    def depth_cost(self):
        return self.work(self.q)

    @property
    def keys(self):
        return self.work(self.k)

    @property
    def attention_cost(self):
        return 3*3137**2+4*sum((785+3*LEVEL[x])*(785+3*LEVEL[y]) for x,y in zip(self.q,self.k,strict=True))

    @property
    def projection(self):
        return 10*(self.depth_cost+11)+2*(self.keys+11)

    @property
    def old(self):
        if self.q[0]!=self.q[1] or self.k in ("LR","RL") or (self.k=="RR" and self.q!="LL"):
            return None
        return Width(LEVEL[self.q[0]],LEVEL[self.k[0]],LEVEL[self.k[1]],self.k=="RR").name


def configs():
    return tuple(Time(q,k) for q,k in product(BOTH,BOTH))+tuple(Time(q,k) for q,k in product(("LL","HH"),REPEAT))


def take():
    return tuple(r for r in configs() if r.old is None or r==Time("LL","RR"))


def change(z,saved,q,k):
    """Only touch the changed cells. Previously retired cells retain their original differences."""
    if q==k:
        return z,saved
    if k<q:
        new,early=contract(z,q,k)
        both=tuple(torch.cat([a,b],dim=1) for a,b in zip(early,saved,strict=True))
        return new,both
    return context(z,saved,q,k,False),tuple(t[:,k-q:] for t in saved)


def keys(z,saved,q,phase):
    if phase=="R":
        # Match H's exact key count and ordering but give L:H a repeated current mean.
        if q==H:
            coarse,_=contract(z,H,L)
        else:
            coarse=z
        return context(coarse,saved,L,H,True)
    return context(z,saved,q,LEVEL[phase],False)


class Timed(Stage):
    def __init__(self,t,c):
        self.config=c
        super().__init__(t,Route(784,11,3,11,LEVEL[c.q[0]],"mean"))

    def compress(self,x,h):
        c=self.config
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        w=LEVEL[c.q[0]]
        z,saved=contract(ordered,784,w)
        for j in range(3,11):
            if j==7:
                v=LEVEL[c.q[1]]
                z,saved=change(z,saved,w,v)
                w=v
            source=keys(z,saved,w,c.k[int(j>=7)])
            z=asymmetric(self.tower.network.encoder.layer[j],z,source)
        expanded=restore(z,[saved],w)
        result=x.new_empty((1,3136,384))
        result.index_copy_(1,idx,expanded[:,1:])
        return torch.cat((expanded[:,:1],result),1),rank


def check(p,old,carry,n):
    c=Time("LL","RR")
    with np.load(OUT/(p+".npz")) as f:
        for job,a,b in ((old,c.name,c.old),(carry,Time("HL","HL").name,switch(H,L).name)):
            with np.load(parent_file(job,p+".npz")) as z:
                for attr in ("support","ix","s","near","third","point"):
                    before=z[b+"."+attr]
                    np.testing.assert_array_equal(f[a+"."+attr],before if attr=="support" else before[:n])


@torch.inference_mode()
def main():
    job,prior=parents()[:2]
    cfg=read(job)
    info=read(prior)
    assert not cfg["probe"] and not info["probe"] and job==info["source"]
    probe="probe" in sys.argv
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    stages={c:Timed(tower,c) for c in take()}
    by=[]
    for p in (P[:1] if probe else P):
        z=extract(p,job,cfg,stages,tap,probe)
        check(p,prior,info["old"],z["items"])
        by.append(z)
    table("checks.csv",by)
    save("summary.json",dict(source=job,old=prior,base=info["old"],asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],
        fold=cfg["fold"],probe=probe,arms=[v.name for v in stages],peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="Q and KV can change independently after B7. R has H keys but repeated mean in ranks 99-294."))


if __name__=="__main__":
    main()
