"""DINO79. Controls varying granularity at fixed sequence length."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from reexpand.core import apply
from reexpand.stage import Stage,Route

RULES=("same","opposite","row","col","diag","rotate","repeat","tail","phase0","phase1","phase2")
PHASES=RULES[-3:]
PAIRS=294
PATTERNS=((0,1,2,3),(0,2,1,3),(0,3,1,2))


@dataclass(frozen=True)
class Group:
    k:int
    method:str
    side=784
    begin=3
    stop=11

    def __post_init__(self):
        assert self.k in (98,196,392)
        assert self.method=="base" or self.k in (196,392) and self.method in RULES

    @property
    def name(self):
        return f"k{self.k}.{self.method}"

    @property
    def length(self):
        return 784+3*self.k

    @property
    def depth_cost(self):
        return 3*3136+8*self.length

    @property
    def attention_cost(self):
        return 3*3137**2+8*(self.length+1)**2

    @property
    def full(self):
        return self.k if self.method=="base" or self.method in PHASES else self.k-98

    @property
    def pairs(self):
        return 0 if self.full==self.k else PAIRS


def plan():
    return [Group(196,m) for m in RULES]+[Group(392,m) for m in ("same","repeat")]


def legacy(k):
    return Route(784,11,3,11,k,"mean")


def group_ids(r,rank):
    a=r.full
    if not r.pairs:
        if r.method=="base":
            full=rank[:a]
            rest=rank[a:]
        else:
            start=a-98
            slab=rank[start:start+PAIRS].view(-1,3)
            i=int(r.method[-1])
            full=torch.cat((rank[:start],slab[:,i]))
            rest=torch.cat((slab[:,(i+1)%3],slab[:,(i+2)%3],rank[start+PAIRS:]))
        return full,rank[:0],rest
    if r.method=="tail":
        return rank[:a],rank[-PAIRS:],rank[a:-PAIRS]
    return rank[:a],rank[a:a+PAIRS],rank[a+PAIRS:]


def selector(h,method):
    n=len(h)
    if method in ("row","col","diag","repeat"):
        return torch.full((n,),dict(row=0,col=1,diag=2,repeat=0)[method],dtype=torch.long,device=h.device)
    # Inputs are L2-normalized third-layer taps in raster order.
    dots=torch.bmm(h,h.transpose(1,2))
    val=torch.stack((dots[:,0,1]+dots[:,2,3],dots[:,0,2]+dots[:,1,3],dots[:,0,3]+dots[:,1,2]),1)
    if method=="opposite":
        return val.argmin(1)
    ix=val.argmax(1)
    if method=="rotate":
        ix=ix.roll(n//2)
    return ix


def arrange(r,rank,h,cells,patterns):
    a,b,c=group_ids(r,rank)
    fine=cells.index_select(0,a).flatten().sort().values
    rest=cells.index_select(0,c.sort().values)
    if r.pairs:
        mid=b.sort().values
        choice=selector(h.index_select(0,mid),r.method)
        paired=cells.index_select(0,mid).gather(1,patterns.index_select(0,choice)).view(-1,2)
    else:
        choice=b
        paired=cells.new_empty((0,2))
    return fine,paired,rest,choice


def fold(x,r,order):
    fine,mid,rest,_=order
    v=x[:,1:]
    exact=v.index_select(1,fine)
    p=v.index_select(1,mid.flatten()).view(1,len(mid),2,384)
    t=v.index_select(1,rest.flatten()).view(1,len(rest),4,384)
    mean=t.float().mean(2).to(v.dtype)
    if r.method=="repeat":
        pair=p.view(1,-1,4,384).float().mean(2).to(v.dtype).repeat_interleave(2,dim=1)
    else:
        pair=p.float().mean(2).to(v.dtype)
    z=torch.cat((x[:,:1],exact,pair,mean),1)
    assert z.shape==(1,r.length+1,384)
    return z,(p,pair,t,mean)


def restore(z,order,saved):
    fine,mid,rest,_=order
    p,pair,t,mean=saved
    out=z.new_empty((1,3136,384))
    start=1+len(fine)
    split=start+len(mid)
    out.index_copy_(1,fine,z[:,1:start])
    def add(index,old,before,after):
        v=(old.float()+(after.float()-before.float()).unsqueeze(2)).to(old.dtype)
        out.index_copy_(1,index.flatten(),v.reshape(1,-1,384))
    if len(mid):
        add(mid,p,pair,z[:,start:split])
    add(rest,t,mean,z[:,split:])
    return torch.cat((z[:,:1],out),1)


class PairStage(Stage):
    def __init__(self,tower,rule):
        self.rule=rule
        self.patterns=torch.tensor(PATTERNS,device=tower.device)
        super().__init__(tower,legacy(rule.k))

    def compress(self,x,h):
        u=F.normalize(h.float(),dim=-1)
        scores=torch.bmm(u,self.early.transpose(1,2)).view(784,4,8,4)
        scores.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-scores.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        order=arrange(self.rule,rank,u,self.layout.cells,self.patterns)
        self.choice=order[-1]
        z,old=fold(x,self.rule,order)
        z=apply(self.tower.network,z,3,11)
        y=restore(z,order,old)
        return y,rank
