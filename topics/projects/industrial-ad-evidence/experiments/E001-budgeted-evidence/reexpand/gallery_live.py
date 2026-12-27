"""DINO74e. Same query stage, several banks encoded offline at different widths."""
from contextlib import ExitStack
from dataclasses import dataclass
import sys
import torch
import numpy as np
from common import OUT,save,parent_file
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from accelerated.bench import stamp,timed
from reexpand.blend_live import Actor,PairStage
from reexpand.gallery_maps import BANKS,name
from reexpand.gallery_map_score import same
from reexpand.native_live import Native,Choice,check as single,schedule
from reexpand.native_maps import name as full
from reexpand.native_score import compressed
from reexpand.progressive import key,CONFIGS
from reexpand.progressive_live import Live,Progress,check as progress
from reexpand.propose import Tap
from reexpand.service import benchmark
from reexpand.stage import Stage
from reviewpath.cpu import Review
from scorecard import parents,read,table
from smalltower.encoder import Small
from timing import observe

READS=((11,),(10,11),(11,12))


def implementation(code,t):
    if code in ("HL","HH"):
        return Progress(0 if code=="HL" else 4,t)
    return Choice(672 if code=="s672" else 784,t,3 if code=="M392" else 0)


@dataclass(frozen=True)
class Combo:
    query:str
    bank:str
    taps:tuple

    @property
    def name(self):
        if self.query=="HL":
            return name(self.bank,self.taps)
        if self.query=="s672":
            return full(672,self.taps)
        return same(self.query,self.taps)

    @property
    def impl(self):
        return implementation(self.query,self.taps)

    @property
    def side(self):
        return self.impl.side

    @property
    def begin(self):
        return self.impl.begin

    @property
    def depth_cost(self):
        return self.impl.depth_cost

    @property
    def attention_cost(self):
        return self.impl.attention_cost


def plan(jobs):
    new,trajectory,blend,medium,large=jobs
    assert all(not read(j)["probe"] for j in jobs)
    assert read(new)["jobs"][1]==trajectory
    assert all(read(j)["source"]==read(new)["jobs"][0] for j in jobs[1:])
    assert [read(j)["side"] for j in (medium,large)]==[672,784]
    by={"HH":trajectory,"M392":blend,"F":large,"s672":medium}
    return {**{Combo("HL",b,t):new for b in BANKS for t in READS},
            **{Combo(k,k,t):j for k,j in by.items() for t in READS}}


def dense(p,choices,ids,refids):
    jobs={r.query:j for r,j in choices.items()}
    out={}
    with ExitStack() as stack:
        f={}
        for k,j in jobs.items():
            m=read(j,p+".json")
            assert m["ids"]==ids and m.get("members",m.get("refs"))[:8]==refids
            f[k]=stack.enter_context(np.load(parent_file(j,p+".npz")))
        for r in choices:
            source=f[r.query]
            if r.query=="HL":
                tag=r.name
            elif r.query=="HH":
                tag=key(CONFIGS[4],r.taps)
            elif r.query=="M392":
                tag=compressed(r.taps)
            else:
                tag="f0."+full(r.side,r.taps)
            keep=f[r.bank]["support"] if r.bank in ("M392","HL","HH") else np.empty((8,0),np.uint16)
            out[r.name]=(*(source[tag+"."+k] for k in ("s","ix","point","near","third")),keep)
    return out


class Matched:
    def __init__(self,query,reference):
        self.query=query
        self.reference=reference
        self.input=query.input
        self.capture=query.capture
        self.side=query.side
        self.build_ms=[]

    def build(self,refs,early):
        # Early template formation is shared and precedes this per-bank measurement.
        if self.query is not self.reference:
            self.query.early.copy_(early)
        start=stamp()
        bank=self.reference.build(refs,None if isinstance(self.reference,Native) else early)
        self.build_ms.append((stamp()-start)*1.e-6)
        return bank


def programs(t,choices):
    def make(r):
        if isinstance(r,Progress):
            return Live(t,r)
        if not r.begin:
            return Native(t,r)
        return Stage(t,r.base) if len(r.link)==1 else PairStage(t,r)
    stages={k:make(k) for k in dict.fromkeys(r.impl for r in choices)}
    return {r:Matched(stages[r.impl],stages[implementation(r.bank,r.taps)]) for r in choices},{3:Tap(t,3)}


def check(v,r):
    return progress(v,r.impl) if isinstance(r.impl,Progress) else single(v,r.impl)


@torch.inference_mode()
def main():
    jobs=parents()[:5]
    cfg=read(jobs[0])
    probe="probe" in sys.argv
    products=P[:1] if probe else P
    choices=plan(jobs)
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([672,784]))
        (net,taps),prep=timed(lambda:programs(t,choices))
        total=sum(benchmark(p,choices,net,taps,cfg["fit"],engine,probe,log,dense,Actor,schedule) for p in products)
    assert total==len(choices)*(30 if probe else 1072)
    table("build.csv",[dict(arm=r.name,product=p,late_bank_ms=x) for r in net
                       for p,x in zip(products,net[r].build_ms,strict=True)])
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
        keys=[r.name for r in choices],compiler=engine.meta,programs=prep,resize=resize,model=init,env=runtime(),
        events=total,batch=1,warm=10,seed=7703,
        boundary="Host RGB to alarm and ordered 2048 pixels on positive. Late bank times exclude shared B3. T16."))


if __name__=="__main__":
    main()
