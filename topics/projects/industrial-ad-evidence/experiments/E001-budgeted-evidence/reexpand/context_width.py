"""DINO67a. Vary query/MLP width independently of spatial key/value width."""
import sys
from dataclasses import dataclass,asdict
import numpy as np
import torch
from torch.nn import functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from common import OUT,expired,save,parent_file
from contrast.score import P
from fastpixels import prepare
from reexpand.propose import Tap
from reexpand.stage import Stage,Route
from reexpand.streamline import contract,restore,extract,switch
from scorecard import parents,read,table
from smalltower.encoder import Small


@dataclass(frozen=True)
class Width:
    q:int
    first:int
    last:int
    repeat:bool=False
    side=784
    begin=3

    def __post_init__(self):
        assert all(0<k<=784 for k in (self.q,self.first,self.last))
        assert not self.repeat or min(self.first,self.last)>=self.q

    @property
    def name(self):
        return f"q{self.q}.k{self.first}.{self.last}"+(".repeat" if self.repeat else "")

    @property
    def depth_cost(self):
        # Spatial queries only. Keys and the CLS token counted separately.
        return 3*3136+8*(784+3*self.q)

    @property
    def keys(self):
        return 3*3136+4*(1568+3*(self.first+self.last))

    @property
    def attention_cost(self):
        return 3*3137**2+4*(785+3*self.q)*(1570+3*(self.first+self.last))

    @property
    def projection(self):
        # Q + output + two 4x MLP projections per Q, plus K and V per KV.
        return 10*(self.depth_cost+11)+2*(self.keys+11)


def specs():
    return (Width(98,98,98),Width(294,294,294),Width(196,196,196),
            Width(98,294,294),Width(294,98,98),Width(98,294,294,True),
            Width(98,294,98),Width(98,98,294),Width(294,98,294),Width(294,294,98))


def context(z,saved,q,k,repeat):
    """Build the KV hidden states in fixed B3 rank order before layer norm."""
    if q==k:
        return z
    if k<q:
        return contract(z,q,k)[0]
    start=1+4*q
    old,mu=saved
    center=z[:,start:start+k-q]
    if repeat:
        patch=center.unsqueeze(2).expand(-1,-1,4,-1)
    else:
        delta=center.float()-mu[:,:k-q].float()
        patch=(old[:,:k-q].float()+delta.unsqueeze(2)).to(z.dtype)
    return torch.cat((z[:,:start],patch.reshape(1,-1,384),z[:,start+k-q:]),1)


def asymmetric(layer,z,source,bias=None):
    h=layer.norm1(z)
    ctx=h if z is source else layer.norm1(source)
    a=layer.attention.attention
    q=a.transpose_for_scores(a.query(h))
    k=a.transpose_for_scores(a.key(ctx))
    v=a.transpose_for_scores(a.value(ctx))
    u=sdpa_attention_forward(a,q,k,v,bias,dropout=0.,is_causal=False,scaling=a.scaling)[0]
    out=layer.attention.output(u.reshape(z.shape),h)
    z=layer.drop_path(layer.layer_scale1(out))+z
    return layer.drop_path(layer.layer_scale2(layer.mlp(layer.norm2(z))))+z


class Cross(Stage):
    def __init__(self,t,c):
        self.config=c
        super().__init__(t,Route(784,11,3,11,c.q,"mean"))

    def compress(self,x,h):
        c=self.config
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        z,saved=contract(ordered,784,c.q)
        for j in range(3,11):
            layer=self.tower.network.encoder.layer[j]
            k=c.first if j<7 else c.last
            source=context(z,saved,c.q,k,c.repeat)
            z=asymmetric(layer,z,source)
        result=restore(z,[saved],c.q)
        restored=x.new_empty((1,3136,384))
        restored.index_copy_(1,idx,result[:,1:])
        return torch.cat((result[:,:1],restored),1),rank


def check(p,old,n):
    with np.load(OUT/(p+".npz")) as f,np.load(parent_file(old,p+".npz")) as back:
        for k in (196,294):
            base=switch(k,k).name
            new=Width(k,k,k).name
            for attr in ("s","point","near","third","ix","support"):
                a=f[new+"."+attr]
                b=back[base+"."+attr]
                np.testing.assert_array_equal(a,b if attr=="support" else b[:n])


@torch.inference_mode()
def main():
    job,old=parents()[:2]
    cfg=read(job)
    assert not cfg["probe"] and read(old)["source"]==job and read(old)["plan"]=="base"
    probe="probe" in sys.argv
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    stages={c:Cross(tower,c) for c in specs()}
    by=[]
    for p in (P[:1] if probe else P):
        expired()
        z=extract(p,job,cfg,stages,tap,probe)
        check(p,old,z["items"])
        by.append(z)
    table("checks.csv",by)
    save("summary.json",dict(source=job,old=old,asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],
        fold=cfg["fold"],probe=probe,arms={v.name:asdict(v) for v in stages},peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="Each query stream is fixed throughout B4-11. Context can change after B7. Back references to B3 residual, no token skipped."))


if __name__=="__main__":
    main()
