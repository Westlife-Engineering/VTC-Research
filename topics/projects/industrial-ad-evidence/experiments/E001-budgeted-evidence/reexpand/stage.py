"""DINO37e/f. One shared 784 prefix, one live allocation, optional depth exit."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from reexpand.core import apply,Layout,Shared,Mass,attention
from reexpand.propose import Tap
from smalltower.stream import Program
from smalltower.service import upload
from smalltower.peaks import PeakBank


@dataclass(frozen=True)
class Route:
    side:int
    stop:int
    begin:int=0
    end:int=0
    k:int=784
    rep:str="phase"
    weight:str="none"
    signal:str="aligned"

    @property
    def name(self):
        if not self.begin:
            return f"s{self.side}.b{self.stop}"
        return f"s{self.side}.b{self.stop}.l{self.begin}-{self.end}.n{self.k}.{self.rep}.{self.weight}.{self.signal}"

    @property
    def design(self):
        return Shared(self.begin,self.end,self.k,"aligned","mean" if self.rep=="mean" else "phase")

    @property
    def depth_cost(self):
        full=(self.side//14)**2
        gap=self.end-self.begin
        return (self.stop-gap)*full+gap*self.design.length

    @property
    def attention_cost(self):
        full=(self.side//14)**2
        gap=self.end-self.begin
        return (self.stop-gap)*(1+full)**2+gap*(1+self.design.length)**2


def plan():
    controls=tuple(Route(s,d) for s in (504,588,672,784) for d in (11,12))
    out={"fixed":controls}
    for start in (3,6):
        for final,end in ((11,10),(11,11),(12,11),(12,12)):
            key=f"v{start}_{end}_{final}"
            out[key]=tuple(Route(784,final,start,end,k,rep) for k in (98,196,392) for rep in ("phase","mean"))
    for w in ("none","two"):
        for k in (98,196,392):
            out[f"units{k}_{w}"]=tuple(Route(784,12,3,11,k,r,w) for r in ("hard","easy","phase","mean"))
    return out


class Stage(Program):
    def __init__(self,net,route):
        self.route=route
        d=net.device
        if route.begin:
            assert route.side==784 and 3<=route.begin<route.end<=route.stop<=12
            assert route.rep in ("mean","phase","hard","easy")
            self.layout=Layout(route.design,d)
            self.early=torch.zeros((784,32,384),device=d)
            self.exclude=torch.zeros(8,dtype=torch.bool,device=d)
            self.bias=attention(Mass(route.begin,route.end,route.k,weight=route.weight),d,net.precision)
        super().__init__(net,route.side)

    def compress(self,x,h):
        r=self.route
        u=F.normalize(h.float(),dim=-1)
        vals=torch.bmm(u,self.early.transpose(1,2)).view(784,4,8,4)
        vals.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        distances=1-vals.amax((2,3))
        if r.signal=="aligned":
            priority=distances.amax(1)
        else:
            raise ValueError(r.signal)
        fine,outer,phase=self.layout.indices(priority)
        if r.rep in ("hard","easy"):
            cell=outer[:,0]//112*28+outer[:,0]%56//2
            indices=distances.argmax(1) if r.rep=="hard" else distances.argmin(1)
            phase=indices.index_select(0,cell)
        z,frozen=self.layout.fold(x,fine,outer,phase)
        z=apply(self.tower.network,z,r.begin,r.end,self.bias)
        return self.layout.unfold(z,frozen,fine,outer),fine

    def encode(self,pixels):
        t=self.tower
        r=self.route
        net=t.network
        x=net.embeddings(t.normalize(pixels))
        x=apply(net,x,0,3)
        third=t.tap(x,r.side)
        if r.begin:
            x=apply(net,x,3,r.begin)
            h=third if r.begin==3 else t.tap(x,r.side)
            x,fine=self.compress(x,h)
            x=apply(net,x,r.end,r.stop)
        else:
            x=apply(net,x,3,r.stop)
            fine=x.new_empty(0,dtype=torch.int64)
        return t.tap(x,r.side),third,fine

    def build(self,refs,early=None):
        if self.route.begin:
            self.early.copy_(early)
        features=[];retained=[]
        for i,rgb in enumerate(refs):
            if self.route.begin:
                self.exclude[i]=True
            f,_,ix=upload(self,rgb)
            features.append(f.clone())
            retained.append(ix.clone())
            if self.route.begin:
                self.exclude[i]=False
        bank=PeakBank(torch.stack(features),self.side)
        return bank,torch.stack(retained)


def early_values(tap,refs):
    u=torch.stack([upload(tap,rgb)[0].clone() for rgb in refs])
    return u.permute(1,0,2,3).reshape(784,32,384).contiguous()


def programs(tower,routes):
    levels=sorted(set(x.begin for x in routes if x.begin))
    sources={i:Tap(tower,i) for i in levels}
    return {r:Stage(tower,r) for r in routes},sources


def build(stages,sources,refs):
    prepared={i:early_values(t,refs) for i,t in sources.items()}
    return {r:stage.build(refs,prepared.get(r.begin)) for r,stage in stages.items()}
