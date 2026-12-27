"""DINO68c. One rank at B3, progressively contract, stop after one or two reads."""
from dataclasses import dataclass
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.audit import account
from reexpand.blend_live import Actor,PairStage,Dual,basic,check as baseline,dense as controls
from reexpand.progressive import Outputs,CONFIGS,key,work
from reexpand.propose import Tap
from reexpand.service import benchmark
from reexpand.stage import Stage,Route
from reviewpath.cpu import Review
from scorecard import read,parents
from smalltower.encoder import Small
from timing import observe


@dataclass(frozen=True)
class Progress:
    index:int
    taps:tuple
    side=784
    begin=3
    rule="map"

    @property
    def name(self):
        return key(CONFIGS[self.index],self.taps)

    @property
    def depth_cost(self):
        return work(CONFIGS[self.index],self.taps)["positions"]

    @property
    def attention_cost(self):
        return work(CONFIGS[self.index],self.taps)["pairs"]


class Live(Outputs):
    def __init__(self,t,r):
        self.dual=r
        super().__init__(t,CONFIGS[r.index],r.taps)

    def build(self,refs,early=None):
        if len(self.taps)==1:
            return Stage.build(self,refs,early)
        return PairStage.build(self,refs,early)


CONTROLS=["s672.b11","s784.b11",basic(11).name,"map.10.11","map.11.12",
          Progress(0,(11,)).name,Progress(1,(11,12)).name,Progress(4,(10,)).name]


def plan(jobs):
    new,base,middle,paired=jobs
    assert all(not read(j)["probe"] for j in jobs)
    assert read(new)["source"]==read(paired)["source"]==read(middle)["sources"][0]==base
    assert read(new)["fold"]==0
    routes={Route(672,11):middle,Route(784,11):base,basic(11):paired,
            Dual("map",(10,11)):paired,Dual("map",(11,12)):paired}
    for j in (0,1,2,3,4,5):
        taps=[(11,),(10,11),(11,12)] if j!=5 else [(10,11),(11,12)]
        if j in (0,1,4):
            taps.insert(0,(10,))
        routes.update({Progress(j,t):new for t in taps})
    return routes


def dense(p,choices,ids,refids):
    data=controls(p,{r:j for r,j in choices.items() if not isinstance(r,Progress)},ids,refids)
    job,=set(j for r,j in choices.items() if isinstance(r,Progress))
    meta=read(job,p+".json")
    assert meta["ids"]==ids and meta["refs"]==refids
    with np.load(parent_file(job,p+".npz")) as f:
        support=f["support"]
        for r,j in choices.items():
            if j==job:
                data[r.name]=(*(f[r.name+"."+a] for a in ("s","ix","point","near","third")),support)
    return data


def check(v,r):
    if not isinstance(r,Progress):
        return baseline(v,r)
    cfg=CONFIGS[r.index]
    sequence=[3136]*3
    for k,n in cfg.runs:
        sequence.extend([784+3*k]*n)
    seq=(sequence+[sequence[-1]])[:max(r.taps)]
    assert sum(seq)==v["layer_positions"] and sum((u+1)**2 for u in seq)==v["attention_pairs"]
    shadow=basic(r.taps[-1]) if len(r.taps)==1 else Dual("map",r.taps)
    return baseline(dict(v,layer_positions=shadow.depth_cost,attention_pairs=shadow.attention_cost),shadow)


def programs(t,choices):
    def make(r):
        if isinstance(r,Progress):
            return Live(t,r)
        return PairStage(t,r) if isinstance(r,Dual) else Stage(t,r)
    return {r:make(r) for r in choices},{3:Tap(t,3)}


@torch.inference_mode()
def main():
    jobs=parents()[:4]
    cfg=read(jobs[0])
    probe="probe" in sys.argv
    choices=plan(jobs)
    products=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([672,784]))
        (stages,taps),prep=timed(lambda:programs(t,choices))
        count=sum(benchmark(p,choices,stages,taps,cfg["fit"],review,probe,log,dense,Actor) for p in products)
    assert count==len(stages)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
             keys=[r.name for r in stages],compiler=review.meta,programs=prep,resize=resize,model=init,
             env=runtime(),events=count,batch=1,warm=10,boundary="Host RGB to alarm and positive 2048 pixel IDs. T16."))


if __name__=="__main__":
    main()
