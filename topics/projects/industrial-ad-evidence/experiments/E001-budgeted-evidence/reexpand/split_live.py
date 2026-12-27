"""DINO52d. Directly measure split schedules with D37's RGB/pixel boundary."""
from dataclasses import dataclass
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.propose import Tap
from reexpand.service import benchmark
from reexpand.stage import Route,Stage
from reexpand.timing_split import Shift,Switching,schedule
from reviewpath.cpu import Review
from scorecard import read,parents
from smalltower.encoder import Small
from timing import observe


@dataclass(frozen=True)
class Cost:
    cfg:Shift
    side=784
    begin=3

    @property
    def name(self):
        return self.cfg.arm

    @property
    def depth_cost(self):
        return self.cfg.positions

    @property
    def attention_cost(self):
        return self.cfg.pairs


def plan(jobs):
    base,mean,phase=jobs
    native=(Route(588,12),Route(784,11),Route(784,12))
    choices={r:base for r in native}
    for rep,job in (("mean",mean),("phase",phase)):
        assert read(job)["source"]==base and read(job)["rep"]==rep and not read(job)["probe"]
        for x in schedule(rep):
            if x.mode=="single" or (x.mode=="nested" and min(x.first,x.last)>0):
                choices[Cost(x)]=job
    return choices


def baseline(p,choices,ids,refids):
    data={}
    for job in dict.fromkeys(choices.values()):
        m=read(job,p+".json")
        assert m["ids"]==ids and m["refs"]==refids and len(m["rest"])==56
        with np.load(parent_file(job,p+".npz")) as f:
            for r,source in choices.items():
                if job==source:
                    data[r.name]=tuple(f[r.name+"."+k] for k in ("s","ix","point","near","third","support"))
    return data


def programs(t,choices):
    stages={r:(Stage(t,r) if isinstance(r,Route) else Switching(t,r.cfg)) for r in choices}
    return stages,{3:Tap(t,3)}


@torch.inference_mode()
def main():
    jobs=parents()[:3]
    probe="probe" in sys.argv
    cfg=read(jobs[0])
    assert not cfg["probe"] and cfg["fold"]==0
    choices=plan(jobs)
    products=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,784]))
        (stages,taps),capture=timed(lambda:programs(t,choices))
        count=sum(benchmark(p,choices,stages,taps,cfg["fit"],review,probe,log,baseline) for p in products)
    assert count==len(stages)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
         keys=[r.name for r in stages],compiler=review.meta,programs=capture,resize=resize,model=init,
         env=runtime(),events=count,batch=1,warm=10,boundary="RGB to alarm and ordered pixels on positive."))


if __name__=="__main__":
    main()
