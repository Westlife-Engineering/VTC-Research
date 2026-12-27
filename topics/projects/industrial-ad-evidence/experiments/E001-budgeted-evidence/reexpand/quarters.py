"""DINO52e1. Six permutations of two wide and two narrow intervals."""
from dataclasses import dataclass
from itertools import combinations
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import device_rgb,prepare
from reexpand.core import Layout
from reexpand.dense import centers,head
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import Route,Stage,early_values
from reexpand.timing_split import Switching,expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


@dataclass(frozen=True)
class Four:
    arm:str

    @property
    def sizes(self):
        return tuple(dict(H=294,M=196,L=98)[x] for x in self.arm)

    @property
    def positions(self):
        return 3*3136+2*sum(784+3*v for v in self.sizes)

    @property
    def pairs(self):
        return 3*3137**2+2*sum((785+3*v)**2 for v in self.sizes)


def menu():
    allpairs=[Four("".join("H" if j in c else "L" for j in range(4))) for c in combinations(range(4),2)]
    assert len({x.positions for x in allpairs})==len({x.pairs for x in allpairs})==1
    assert all(v.positions==20384 for v in allpairs)
    return allpairs+[Four("MMMM")]


class Interval(Switching):
    def __init__(self,t,c):
        self.cfg=c
        self.sizes=c.sizes
        self.layouts={v:Layout(Route(784,11,3,11,v,"mean").design,t.device) for v in set(self.sizes)}
        Stage.__init__(self,t,Route(784,11,3,11,196,"mean"))

    def compress(self,x,h):
        q=F.normalize(h.float(),dim=-1)
        z=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        z.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        rank=(1-z.amax((2,3))).amax(1).argsort(stable=True,descending=True)
        trace=[]
        for i,k in enumerate(self.sizes):
            x,fine=self.subsequence(x,3+2*i,5+2*i,self.layouts[k],rank,k)
            trace.append(fine)
        return x,torch.cat(trace)


def extract(p,source,cfg,stages,tap,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(source,p+".json")
    assert meta["ids"]==[r["id"] for r in rows+h] and meta["rest"]==[r["id"] for r in rest]
    assert meta["refs"]==[r["id"] for r in refs]
    items=rows+h+rest
    if probe:
        items=items[:18]
    ref=[device_rgb(load_rgb(r)) for r in refs]
    early=early_values(tap,ref)
    banks={c:v.build(ref,early) for c,v in stages.items()}
    tab=grid(784)
    w=head(cfg["fit"],p)
    values={c:[] for c in stages}
    out={}
    with np.load(parent_file(source,p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
    for row,rank in zip(items,ranks,strict=True):
        expired()
        img=device_rgb(load_rgb(row))
        top={k:expected(rank,k) for k in (98,196,294)}
        for c,stage in stages.items():
            z,h,ix=upload(stage,img)
            np.testing.assert_array_equal(ix.cpu().numpy(),np.concatenate([top[k] for k in c.sizes]))
            values[c].append(observe(z,h,banks[c][0],tab))
    for c,records in values.items():
        s,ix,near,t=map(np.stack,zip(*records,strict=True))
        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
        assert s[:16].std()>1.e-8
        point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,w)
        for k,v in dict(s=s,ix=ix,point=point,near=near,third=t,support=banks[c][1].cpu().numpy().astype(np.uint16)).items():
            out[c.arm+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,len(items),len(stages),flush=True)
    return dict(product=p,items=len(items),arms=len(stages))


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    source=parents()[0]
    info=read(source)
    assert not info["probe"] and info["fold"] in range(8)
    prepare(784)
    net=Small(info["asset"])
    tap=Tap(net,3)
    stages={c:Interval(net,c) for c in menu()}
    data=[extract(p,source,info,stages,tap,probe) for p in (P[:1] if probe else P)]
    table("by.csv",data)
    save("summary.json",dict(source=source,fold=info["fold"],fit=info["fit"],pool=info["pool"],probe=probe,
        intervals=[[4,5],[6,7],[8,9],[10,11]],arms={c.arm:c.sizes for c in stages},peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
