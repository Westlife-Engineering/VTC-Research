"""DINO57c. Shared live benchmark at the D37 observation and delivery boundary."""
import sys
import torch
from accelerated.bench import timed
from common import OUT,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.propose import Tap
from reexpand.service import benchmark,truth
from reexpand.split_live import Cost,baseline
from reexpand.stage import Stage,Route
from reexpand.stream_score import OLD
from reexpand.streamline import Gradual,Decrease,designs,switch
from reexpand.timing_split import Switching
from reviewpath.cpu import Review
from scorecard import parents,read
from smalltower.encoder import Small
from timing import observe


def plan(jobs):
    original,medium,early,core,timing=jobs
    assert read(original)["fold"]==0 and read(medium)["side"]==672 and read(medium)["exact"]
    for k,s in zip(jobs[2:],("mean","base","timing"),strict=True):
        v=read(k)
        assert v["source"]==original and (v.get("rep") or v.get("plan"))==s
    choices={Route(588,12):original,Route(672,11):medium,Route(784,11):original,
             Route(784,11,3,11,98,"mean"):original}
    choices.update({Cost(c):early for c in OLD})
    choices.update({c:core for c in designs()["base"]})
    choices.update({switch(392,98,k):timing for k in (1,2,3,7)})
    assert len(choices)==19 and all(not read(j)["probe"] for j in jobs)
    return choices


def dense(p,choices,ids,refids):
    a={r:j for r,j in choices.items() if r.side!=672}
    b={r:j for r,j in choices.items() if r.side==672}
    return {**baseline(p,a,ids,refids),**truth(p,b,ids,refids)}


def prepare_stages(t,choices):
    layers={}
    for r in choices:
        if isinstance(r,Route):
            layers[r]=Stage(t,r)
        elif isinstance(r,Cost):
            layers[r]=Switching(t,r.cfg)
        else:
            assert isinstance(r,Decrease)
            layers[r]=Gradual(t,r)
    return layers,{3:Tap(t,3)}


@torch.inference_mode()
def main():
    jobs=parents()[:5]
    probe="probe" in sys.argv
    cfg=read(jobs[0])
    choices=plan(jobs)
    products=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,672,784]))
        (stages,taps),capture=timed(lambda:prepare_stages(t,choices))
        count=sum(benchmark(p,choices,stages,taps,cfg["fit"],review,probe,log,dense) for p in products)
    assert count==len(stages)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
         keys=[r.name for r in stages],compiler=review.meta,programs=capture,resize=resize,model=init,
         env=runtime(),events=count,batch=1,warm=10,boundary="PIL RGB to alarm and ordered pixels on positive."))


if __name__=="__main__":
    main()
