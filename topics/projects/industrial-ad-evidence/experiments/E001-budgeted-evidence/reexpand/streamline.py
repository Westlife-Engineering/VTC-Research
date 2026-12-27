"""DINO57a. A single rank permutation and a sequence of irreversible contractions."""
from dataclasses import dataclass
from itertools import groupby
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.core import apply
from reexpand.dense import head,centers
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import Stage,Route,early_values
from reexpand.timing_split import expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


@dataclass(frozen=True)
class Decrease:
    ks:tuple
    reset:bool=False
    side=784
    begin=3

    def __post_init__(self):
        if len(self.ks)!=8 or not all(type(k) is int and 0<k<784 for k in self.ks) or sorted(self.ks,reverse=True)!=list(self.ks):
            raise ValueError("expected eight non-increasing widths in [1,783]")

    @property
    def name(self):
        return ("reset." if self.reset else "carry.")+".".join(f"{k}x{n}" for k,n in self.runs)

    @property
    def runs(self):
        return tuple((k,len(list(g))) for k,g in groupby(self.ks))

    @property
    def depth_cost(self):
        return 3*3136+sum(784+3*k for k in self.ks)

    @property
    def attention_cost(self):
        return 3*3137**2+sum((785+3*k)**2 for k in self.ks)


def switch(a,b,step=4,reset=False):
    return Decrease((a,)*step+(b,)*(8-step),reset)


def quarters(a,b,c,d):
    return Decrease((a,a,b,b,c,c,d,d))


def designs():
    # core is predetermined, extensions explore decay speed and the location of the switch.
    base=(switch(196,196),switch(392,392),switch(294,98),switch(294,98,reset=True),
          quarters(392,196,98,98),switch(392,98),switch(392,196),switch(294,294))
    timing=tuple(switch(392,98,t) for t in (1,2,3,5,6,7))
    dose=(switch(588,98,2),switch(588,98),switch(392,49),switch(392,147),
          switch(490,98),switch(343,49),switch(245,147),quarters(343,245,147,49))
    arms=base+timing+dose
    assert len(set(v.name for v in arms))==len(arms)
    assert len({base[i].depth_cost for i in (0,2,3,4)})==1
    return dict(base=base,timing=timing,dose=dose)


def contract(current,already,k):
    # Layout: CLS, 4*already active, one per each retired cell, in original rank order.
    assert current.shape==(1,785+3*already,384) and 0<k<already<=784
    active=current[:,1+4*k:1+4*already].reshape(1,already-k,4,384)
    center=active.float().mean(2).to(current.dtype)
    z=torch.cat((current[:,:1+4*k],center,current[:,1+4*already:]),1)
    assert z.shape==(1,785+3*k,384)
    return z,(active,center)


def restore(z,history,k):
    assert z.shape==(1,785+3*k,384)
    if len(history)==1:
        saved,initial=history[0]
    else:
        saved=torch.cat([q[0] for q in reversed(history)],1)
        initial=torch.cat([q[1] for q in reversed(history)],1)
    evolved=z[:,1+4*k:]
    assert evolved.shape==initial.shape==(1,784-k,384)
    outer=(saved.float()+(evolved.float()-initial.float()).unsqueeze(2)).to(z.dtype)
    return torch.cat((z[:,:1+4*k],outer.reshape(1,-1,384)),1)


def run_segments(z,config,blocks):
    count=784
    history=[]
    begin=3
    for k,n in config.runs:
        if config.reset and count<784:
            z=restore(z,history,count)
            count=784
            history=[]
        z,old=contract(z,count,k)
        history.append(old)
        z=blocks(z,begin,begin+n)
        count=k
        begin+=n
    assert begin==11
    return restore(z,history,count)


class Gradual(Stage):
    def __init__(self,t,c):
        self.config=c
        super().__init__(t,Route(784,11,3,11,c.ks[0],"mean"))

    def compress(self,x,h):
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        idx=self.layout.cells.index_select(0,rank).flatten()
        ordered=torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)
        def evaluate(t,a,b):
            return apply(self.tower.network,t,a,b)
        result=run_segments(ordered,self.config,evaluate)
        restored=x.new_empty((1,3136,384))
        restored.index_copy_(1,idx,result[:,1:])
        return torch.cat((result[:,:1],restored),1),rank


def extract(p,job,cfg,stages,tap,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(job,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs],rest=[r["id"] for r in rest])
    items=rows+h+rest
    if probe:
        items=items[:28]
    ref=[device_rgb(load_rgb(r)) for r in refs]
    early=early_values(tap,ref)
    banks={c:v.build(ref,early) for c,v in stages.items()}
    model=head(cfg["fit"],p)
    tab=grid(784)
    out={};values={c:[] for c in stages}
    support=next(iter(banks.values()))[1].cpu().numpy().astype("<u2")
    with np.load(parent_file(job,p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
        for k in (98,196,392):
            typ=Route(784,11,3,11,k,"mean")
            np.testing.assert_array_equal(f[typ.name+".support"],np.stack([expected(r,k) for r in support]))
    for r,rank in zip(items,ranks,strict=True):
        expired()
        rgb=device_rgb(load_rgb(r))
        for c,stage in stages.items():
            z,t,selected=upload(stage,rgb)
            np.testing.assert_array_equal(selected.cpu().numpy(),rank)
            values[c].append(observe(z,t,banks[c][0],tab))
    for c,records in values.items():
        np.testing.assert_array_equal(support,banks[c][1].cpu().numpy())
        s,ix,near,t=map(np.stack,zip(*records,strict=True))
        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
        pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
        for k,v in dict(s=s,ix=ix,point=pt,near=near,third=t,support=support).items():
            out[c.name+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),len(stages),flush=True)
    return dict(product=p,items=len(items),arms=len(stages))


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    plan=sys.argv[1]
    source=parents()[0]
    cfg=read(source)
    assert not cfg["probe"] and cfg["fold"] in range(8)
    prepare(784)
    net=Small(cfg["asset"])
    tap=Tap(net,3)
    stages={c:Gradual(net,c) for c in designs()[plan]}
    scope=P[:1] if probe else P
    records=[extract(p,source,cfg,stages,tap,probe) for p in scope]
    table("by.csv",records)
    save("summary.json",dict(source=source,plan=plan,arms={c.name:dict(ks=c.ks,reset=c.reset) for c in stages},
                fold=cfg["fold"],asset=cfg["asset"],pool=cfg["pool"],fit=cfg["fit"],probe=probe,
                peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
