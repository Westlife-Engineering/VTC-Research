"""DINO67e. Replay the two-axis width crossing with exact bound search."""
import sys
import torch
import numpy as np
from accelerated.bench import timed
from common import OUT,save,parent_file
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.audit import account
from reexpand.cross_times import Time,Timed,configs
from reexpand.exit_live import dense as controls
from reexpand.propose import Tap
from reexpand.service import benchmark
from reexpand.stage import Stage,Route
from reviewpath.cpu import Review
from scorecard import parents,read
from smalltower.encoder import Small
from timing import observe

BACK=[Route(784,11),Route(784,11,3,11,196,"mean"),Route(784,11,3,11,392,"mean")]
CONTROLS=[r.name for r in BACK]+["QLL.KLL","QHH.KHH","QHL.KHL","QLH.KLH","QLL.KHL"]


def plan(jobs):
    new,old,base=jobs
    assert read(new)["old"]==old and read(new)["source"]==read(old)["source"]==base
    assert read(base)["fold"]==0 and all(not read(j)["probe"] for j in jobs)
    return {**{r:base for r in BACK},**{r:new if r.old is None else old for r in configs()}}


def dense(p,choices,ids,refids):
    data=controls(p,{r:j for r,j in choices.items() if r in BACK},ids,refids)
    for j in dict.fromkeys(j for r,j in choices.items() if r not in BACK):
        meta=read(j,p+".json")
        assert meta["ids"]==ids and meta["refs"]==refids
        with np.load(parent_file(j,p+".npz")) as z:
            for r,src in choices.items():
                if j==src:
                    stem=r.old or r.name
                    data[r.name]=tuple(z[stem+"."+k] for k in ("s","ix","point","near","third","support"))
    return data


def check(v,r):
    if r in BACK:
        return account(v,r)
    def schedule(k):
        return [3136]*3+sum(([784+3*(98 if c=="L" else 294)]*4 for c in k),[])
    q,k=schedule(r.q),schedule(r.k)
    assert v["layer_positions"]==sum(q)
    assert v["attention_pairs"]==sum((a+1)*(b+1) for a,b in zip(q,k,strict=True))
    assert r.keys==sum(k)
    shadow=BACK[1]
    return account(dict(v,layer_positions=shadow.depth_cost,attention_pairs=shadow.attention_cost),shadow)


def programs(t,choices):
    return {r:Timed(t,r) if isinstance(r,Time) else Stage(t,r) for r in choices},{3:Tap(t,3)}


@torch.inference_mode()
def main():
    jobs=parents()[:3]
    probe="probe" in sys.argv
    cfg=read(jobs[0])
    choices=plan(jobs)
    products=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare(784))
        (stages,taps),capture=timed(lambda:programs(t,choices))
        count=sum(benchmark(p,choices,stages,taps,cfg["fit"],review,probe,log,dense) for p in products)
    assert count==len(stages)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
         keys=[r.name for r in stages],compiler=review.meta,programs=capture,resize=resize,model=init,
         env=runtime(),events=count,batch=1,warm=10,boundary="PIL RGB to alarm and ordered pixels on positive. T16."))


if __name__=="__main__":
    main()
