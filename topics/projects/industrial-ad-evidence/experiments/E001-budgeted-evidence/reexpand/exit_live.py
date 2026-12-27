"""DINO64c. Static single-exit arms timed through positive pixel delivery."""
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from reexpand.exit_score import NATIVE,BACK,compressed,supplement
from reexpand.service import benchmark
from reexpand.stage import Route,programs
from reviewpath.cpu import Review
from scorecard import read,parents
from smalltower.encoder import Small
from timing import observe


def plan(jobs):
    base,early,more,middle,large=jobs
    assert all(not read(j)["probe"] for j in jobs)
    assert read(early)["sources"]==read(more)["sources"]==[base]
    assert read(middle)["sources"][0]==read(large)["sources"][0]==base
    assert read(base)["fold"]==0
    return {**{r:base for r in BACK if r.stop!=12 or r.side==588},
            **{r:early for r in compressed()},**{r:more for r in supplement()},
            **{r:(middle if r.side==672 else large) for r in NATIVE}}


def dense(p,choices,ids,refids):
    data={}
    for job in dict.fromkeys(choices.values()):
        m=read(job,p+".json")
        assert m["ids"]==ids
        native="members" in m
        assert (m["members"][:8] if native else m["refs"])==refids
        with np.load(parent_file(job,p+".npz")) as f:
            for r,source in choices.items():
                if source==job:
                    prefix=("f0." if native else "")+r.name+"."
                    keep=f[prefix+"support"] if r.begin else np.empty((8,0),dtype=np.uint16)
                    data[r.name]=(*(f[prefix+k] for k in ("s","ix","point","near","third")),keep)
    return data


@torch.inference_mode()
def main():
    jobs=parents()[:5]
    cfg=read(jobs[0])
    probe="probe" in sys.argv
    choices=plan(jobs)
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,672,784]))
        (stages,taps),prep=timed(lambda:programs(t,choices))
        total=sum(benchmark(p,choices,stages,taps,cfg["fit"],engine,probe,log,dense) for p in products)
    assert total==len(choices)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
         keys=[r.name for r in choices],compiler=engine.meta,programs=prep,resize=resize,model=init,
         env=runtime(),events=total,batch=1,warm=10,
         boundary="RGB to CPU alarm and positive 2048 pixels. Single cutoff from 16 normals. Single-exit towers."))


if __name__=="__main__":
    main()
