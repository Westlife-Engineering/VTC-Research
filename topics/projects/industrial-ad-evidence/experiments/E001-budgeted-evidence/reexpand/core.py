"""DINO37. Temporarily share middle-layer updates within 2x2 patch groups.

The dense mode is a numerical control. Selected groups never merge. All others
pass only a representative through the middle blocks. Restoring within-group
differences is equivalent in real arithmetic to sharing one residual update.
"""
from dataclasses import dataclass
from math import log
import numpy as np
import torch
from spatialzoom.regions import distributed,overlap
from smalltower.stream import Program


@dataclass(frozen=True)
class Spec:
    begin:int
    end:int
    keep:int=196
    selection:str="mix"
    representative:str="mean"
    residual:float=1.

    @property
    def key(self):
        return f"l{self.begin}-{self.end}.k{self.keep}.{self.selection}.{self.representative}.r{round(self.residual*100)}"

    @property
    def length(self):
        return 784+3*self.keep

    @property
    def work(self):
        return (self.end-self.begin)*self.length+(12-self.end+self.begin)*3136


FULL=Spec(0,0,784,"dense")


@dataclass(frozen=True)
class Mass(Spec):
    weight:str="four"

    @property
    def key(self):
        return super().key+"."+self.weight

    @property
    def work(self):
        return 12*3136 if self.weight=="repeat" else super().work


def family(begin,end,rep):
    return tuple(Mass(begin,end,representative=rep,weight=w)
                 for w in ("none","zero","two","four","permuted","repeat"))


@dataclass(frozen=True)
class Shared(Spec):
    change:str="free"

    @property
    def key(self):
        return super().key+"."+self.change


def internal(b):
    return tuple(Shared(b,11,196,key,"phase") for key in ("aligned","global","within","context","same"))+(
            Shared(b,11,196,"aligned","phase",change="donor"),)


SETS={
    "check":(FULL,Spec(3,9,784),Spec(0,12,196,"mix","phase"),Spec(3,11),Spec(3,11,residual=0.)),
    "start":tuple(Spec(start,11) for start in (0,1,3,6,9)),
    "stop":tuple(Spec(3,end) for end in (6,9,10,12)),
    "delta":tuple(Spec(3,11,representative=rep,residual=r) for rep in ("mean","phase") for r in (0.,.5,1.)),
    "place":tuple(Spec(3,11,196,key) for key in ("area","spread","flip","center","donor")),
    "width":tuple(Spec(3,11,k) for k in (0,49,98,392,588)),
    "massAvg":family(3,11,"mean"),
    "massPhase":family(3,11,"phase"),
    "massEntry":family(0,12,"phase"),
    "massEarly":family(0,11,"mean"),
    **{"internal"+str(b):internal(b) for b in (0,2,3,6)},
    **{"quota"+str(b):tuple(Shared(b,11,k,"aligned",rep) for rep in ("phase","mean") for k in (98,196,392))
       for b in (2,3,6)},
}


class Layout:
    def __init__(self,spec,device):
        self.spec=spec
        self.cells=torch.arange(3136,device=device).view(28,2,28,2).transpose(1,2).reshape(784,4)
        self.order=torch.tensor(distributed(),device=device)
        self.weight=torch.tensor(overlap(),device=device)
        k=torch.arange(784,device=device)
        self.middle=((k//28*2-27).square()+(k%28*2-27).square()).argsort(stable=True)
        self.phase=2*((k//28)%2)+k%2

    def rank(self,low):
        if isinstance(self.spec,Shared):
            return low.argsort(stable=True,descending=True)
        mode=self.spec.selection
        if mode=="spread":
            return self.order
        if mode=="center":
            return self.middle
        assert mode in ("mix","donor","area","flip")
        w=self.weight
        x=(w@low.view(20,20).double()@w.T).flatten()
        if mode!="area":
            x.index_fill_(0,self.order[:49],torch.inf)
        ids=x.argsort(stable=True,descending=True)
        return 783-ids if mode=="flip" else ids

    def indices(self,low):
        rank=self.rank(low)
        k=self.spec.keep
        fine=self.cells.index_select(0,rank[:k]).flatten().sort().values
        rest=rank[k:].sort().values
        outer=self.cells.index_select(0,rest)
        return fine,outer,self.phase.index_select(0,rest)

    def fold(self,state,fine,outer,phase):
        cls,patches=state[:,:1],state[:,1:]
        a=patches.index_select(1,fine)
        g=patches.index_select(1,outer.flatten()).view(1,len(outer),4,384)
        if self.spec.representative=="mean":
            ref=g.float().mean(2).to(state.dtype)
        else:
            assert self.spec.representative=="phase"
            ref=g.gather(2,phase.view(1,-1,1,1).expand(1,-1,1,384)).squeeze(2)
        compact=torch.cat((cls,a,ref),dim=1)
        return compact,(g,ref)

    def unfold(self,state,archived,fine,outer):
        fine_end=1+len(fine)
        coarse=state[:,fine_end:]
        g,ref=archived
        if self.spec.residual==1.:
            updated=(g.float()+(coarse.float()-ref.float()).unsqueeze(2)).to(state.dtype)
        elif self.spec.residual==0.:
            updated=coarse.unsqueeze(2).expand(-1,-1,4,-1)
        else:
            residual=g.float()-ref.float().unsqueeze(2)
            updated=(coarse.float().unsqueeze(2)+self.spec.residual*residual).to(state.dtype)
        out=state.new_empty((1,3136,384))
        out.index_copy_(1,fine,state[:,1:fine_end])
        out.index_copy_(1,outer.flatten(),updated.reshape(1,-1,384))
        return torch.cat((state[:,:1],out),dim=1)


def apply(net,state,start,stop,bias=None):
    for i in range(start,stop):
        state=net.encoder.layer[i](state,head_mask=bias)[0]
    return state


def attention(spec,device,dtype):
    """Every unmerged key (including class) has unit mass.

    Bias is broadcast over heads and query positions. A static permutation
    preserves the number of boosted keys and never reallocates mass to CLS.
    """
    weight=getattr(spec,"weight","none")
    if weight in ("none","repeat"):
        return None
    assert weight in ("zero","two","four","permuted")
    k=1+spec.length
    a=np.zeros((k+7)//8*8,dtype=float)
    a[1+4*spec.keep:k]=log({"zero":1,"two":2,"four":4,"permuted":4}[weight])
    if weight=="permuted":
        a[1:k]=np.random.default_rng(37001).permutation(a[1:k])
    return torch.tensor(a,device=device,dtype=dtype)[None,None,None,:k]


def middle(net,z,s,bias):
    if getattr(s,"weight","none")!="repeat":
        return apply(net,z,s.begin,s.end,bias)
    # Algebraic reference for log(4) attention. Identical tokens pass the
    # same pointwise maps and attend to the same key/value multiset.
    n=1+4*s.keep
    copies=z[:,n:].repeat_interleave(4,dim=1)
    repeated=torch.cat((z[:,:n],copies),dim=1)
    assert repeated.shape[1]==3137
    full=apply(net,repeated,s.begin,s.end)
    return torch.cat((full[:,:n],full[:,n::4]),dim=1)


class Compressed(Program):
    def __init__(self,tower,spec):
        self.spec=spec
        self.layout=Layout(spec,tower.device)
        self.bias=attention(spec,tower.device,tower.precision)
        self.map=torch.zeros(400,dtype=torch.float32,device=tower.device)
        super().__init__(tower,784)

    def encode(self,pixels):
        s=self.spec
        net=self.tower.network
        x=net.embeddings(self.tower.normalize(pixels))
        if s==FULL:
            return self.tower.tap(apply(net,x,0,12),784),self.layout.cells.flatten().sort().values
        fine,outer,phase=self.layout.indices(self.map)
        x=apply(net,x,0,s.begin)
        z,frozen=self.layout.fold(x,fine,outer,phase)
        z=middle(net,z,s,self.bias)
        x=self.layout.unfold(z,frozen,fine,outer)
        x=apply(net,x,s.end,12)
        return self.tower.tap(x,784),fine
