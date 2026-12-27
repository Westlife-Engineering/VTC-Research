"""DINO77c. Counterbalanced B1 service from decoded RGB to positive ordered outputs."""
from dataclasses import dataclass
import sys
import torch
import numpy as np
from accelerated.bench import timed
from common import OUT,save,parent_file
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from nativerange.verify_time import account
from reexpand.blend_bank import FieldBank
from reexpand.blend_live import Actor,PairStage,basic
from reexpand.core import apply
from reexpand.native_maps import ALL,TILE,SIZES,name
from reexpand.native_score import compressed
from reexpand.propose import Tap
from reexpand.service import benchmark
from reexpand.stage import Stage,Route
from reviewpath.cpu import Review
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from timing import observe


@dataclass(frozen=True)
class Choice:
    side:int
    link:tuple
    begin:int
    rule="map"

    @property
    def base(self):
        d=max(self.link)
        return basic(d) if self.begin else Route(self.side,d)

    @property
    def name(self):
        return compressed(self.link) if self.begin else name(self.side,self.link)

    @property
    def depth_cost(self):
        return self.base.depth_cost

    @property
    def attention_cost(self):
        return self.base.attention_cost


def plan(jobs):
    assert len(jobs)==7 and [read(j)["side"] for j in jobs[:6]]==list(SIZES)
    assert read(jobs[6])["fold"]==0 and all(not read(j)["probe"] for j in jobs)
    for k in ("fit","asset","pool"):
        assert len({read(j)[k] for j in jobs})==1
    return {Choice(s or 784,link,0 if s else 3):j
            for s,j in zip((*SIZES,None),jobs,strict=True) for link in ALL}


def dense(p,choices,ids,refids):
    data={}
    for j in dict.fromkeys(choices.values()):
        m=read(j,p+".json")
        assert m["ids"]==ids and (m.get("members") or m["refs"])[:8]==refids
        with np.load(parent_file(j,p+".npz")) as f:
            for route,source in choices.items():
                if source==j:
                    stem=("" if route.begin else "f0.")+route.name+"."
                    support=f["support"] if route.begin else np.empty((8,0),dtype=np.uint16)
                    data[route.name]=(*(f[stem+k] for k in ("s","ix","point","near","third")),support)
    return data


class Native(Stage):
    def __init__(self,model,r):
        self.link=r.link
        super().__init__(model,r.base)

    def encode(self,pixels):
        if len(self.link)==1:
            return super().encode(pixels)
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(x,self.side)
        a,b=self.link
        x=apply(t.network,x,3,a)
        y=apply(t.network,x,a,b)
        return torch.stack((t.tap(x,self.side),t.tap(y,self.side))),h,x.new_empty(0,dtype=torch.int64)

    def build(self,refs,early=None):
        assert early is None
        keys,keep=[],[]
        for im in refs:
            z,_,empty=upload(self,im)
            keys.append(z.clone())
            keep.append(empty.clone())
        if len(self.link)==1:
            bank=PeakBank(torch.stack(keys),self.side,TILE[self.side])
        else:
            banks=[PeakBank(torch.stack([z[i] for z in keys]),self.side,TILE[self.side]) for i in (0,1)]
            bank=FieldBank(banks,"map")
        return bank,torch.stack(keep)


def stages(t,choices):
    def get(r):
        if not r.begin:
            return Native(t,r)
        return PairStage(t,r) if len(r.link)==2 else Stage(t,r.base)
    return {r:get(r) for r in choices},{3:Tap(t,3)}


def check(v,r):
    depth=len(r.link)
    assert v["lookup"]%depth==0 and v["dots"]==v["early"]+v["lookup"]
    lookup=v["lookup"]//depth
    data=account(dict(v,lookup=lookup,dots=lookup+v["early"]),r.base,TILE[r.side])
    data.update(full_queries=depth*data["full_queries"],dots=v["dots"],
                local_dots=depth*(data["local_dots"]-v["early"])+v["early"])
    return data


def schedule(dev,keys,p):
    n=len(keys)
    # Fixed permutation, then rotate per unit and reverse all requests on the return trip.
    perm=tuple(np.random.default_rng(7703+P.index(p)).permutation(n))
    order=tuple(keys[i] for i in perm)
    for phase in ("warm","forward","reverse"):
        items=range(10 if phase=="warm" else len(dev))
        for i in reversed(items) if phase=="reverse" else items:
            a=i%n
            seq=order[a:]+order[:a]
            yield phase,seq[::-1] if phase=="reverse" else seq,(i,)


@torch.inference_mode()
def main():
    jobs=parents()[:7]
    probe="probe" in sys.argv
    products=P[:1] if probe else P
    choices=plan(jobs)
    cfg=read(jobs[-1])
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare(list(SIZES)))
        (net,taps),prep=timed(lambda:stages(t,choices))
        events=sum(benchmark(p,choices,net,taps,cfg["fit"],engine,probe,log,dense,Actor,schedule) for p in products)
    assert events==len(choices)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
        keys=[r.name for r in choices],compiler=engine.meta,programs=prep,resize=resize,model=init,env=runtime(),
        events=events,batch=1,warm=10,seed=7703,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        boundary="Host RGB to alarm and ordered 2048 pixels on positive. T16. Interleaved inside unit."))


if __name__=="__main__":
    main()
