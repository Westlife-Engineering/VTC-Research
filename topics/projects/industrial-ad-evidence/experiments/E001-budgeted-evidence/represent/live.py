"""D63b. Phase-zero routes only. The static plan changes the CUDA graph's gathers."""
from dataclasses import asdict
import torch
from accelerated.bench import timed
from common import OUT,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.service import benchmark
from reexpand.stage import programs
from represent.geometry import positions,SIZES,TEMPLATES
from represent.score import PatternRoute,make
from reviewpath.cpu import Review
from scorecard import parents,read
from smalltower.encoder import Small
from timing import observe

PRIMARY=("parity","same","cross","mean")


def paths(jobs):
    assert len(jobs)==2 and tuple(read(j)["k"] for j in jobs)==SIZES
    assert len({(read(j)["fit"],read(j)["asset"]) for j in jobs})==1
    choices={}
    for k,j in zip(SIZES,jobs,strict=True):
        opts=read(j)["routes"]
        for name in PRIMARY:
            r=make(k,name)
            assert PatternRoute(**opts[r.name])==r
            choices[r]=j
    return choices


def load(tower,choices):
    stages,taps=programs(tower,choices)
    plans=torch.as_tensor(positions(),device=tower.device)
    for r,stage in stages.items():
        if r.rep=="phase":
            stage.layout.phase.copy_(plans[TEMPLATES.index(r.template),0])
    return stages,taps


@torch.inference_mode()
def main():
    jobs=parents()[:2]
    src=read(jobs[0])
    choices=paths(jobs)
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(src["asset"]))
        _,resize=timed(lambda:prepare(784))
        (stages,taps),prep=timed(lambda:load(t,choices))
        total=sum(benchmark(p,choices,stages,taps,src["fit"],engine,False,log) for p in P)
    assert total==len(choices)*1072
    save("summary.json",dict(jobs=jobs,asset=src["asset"],fit=src["fit"],probe=False,products=P,
         keys=[r.name for r in choices],routes={r.name:asdict(r) for r in choices},compiler=engine.meta,
         programs=prep,resize=resize,model=init,env=runtime(),events=total,batch=1,warm=10,
         boundary="Single decoded PIL RGB to alert and positive 2048 ordered host pixel ids. Excludes logging and IO."))

if __name__=="__main__":
    main()
