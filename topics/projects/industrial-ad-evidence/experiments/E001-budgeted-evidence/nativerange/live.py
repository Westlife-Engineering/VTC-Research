"""D53b. D37 service, with D27 tiling for the three newly admitted native sizes."""
from dataclasses import asdict
import sys
import torch
from accelerated.bench import timed
from common import OUT,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from nativerange.dense import SIZES,TILE_ALL,DEPTHS,TARGET
from reexpand.propose import Tap
from reexpand.service import benchmark,index
from reexpand.stage import Route,Stage
from reviewpath.cpu import Review
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from timing import observe


class Native(Stage):
    def build(self,refs,early=None):
        assert not self.route.begin and early is None
        features=[];kept=[]
        for rgb in refs:
            x,_,empty=upload(self,rgb)
            features.append(x.clone())
            kept.append(empty.clone())
        return PeakBank(torch.stack(features),self.side,TILE_ALL[self.side]),torch.stack(kept)


def paths(jobs):
    assert [read(v)["side"] for v in jobs[:5]]==list(SIZES)
    assert all(read(v)["exact"] for v in jobs[:5])
    assert len(set((read(v)["fit"],read(v)["asset"]) for v in jobs))==1
    mapping=index(jobs)
    options=[Route(s,d) for s in SIZES for d in DEPTHS]+[Route(784,d) for d in DEPTHS]+[TARGET]
    return {r:mapping[r] for r in options}


def load(tower,routes):
    first={3:Tap(tower,3)}
    return {r:(Stage if r.begin else Native)(tower,r) for r in routes},first


@torch.inference_mode()
def main():
    probe="probe" in sys.argv
    jobs=parents()[:7]
    src=read(jobs[0])
    choices=paths(jobs)
    products=P[:1] if probe else P
    engine=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(src["asset"]))
        _,resize=timed(lambda:prepare(sorted({r.side for r in choices})))
        (stages,taps),prep=timed(lambda:load(t,choices))
        total=sum(benchmark(p,choices,stages,taps,src["fit"],engine,probe,log) for p in products)
    assert total==len(choices)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=src["asset"],fit=src["fit"],probe=probe,products=products,
         keys=[r.name for r in choices],routes={r.name:asdict(r) for r in choices},compiler=engine.meta,
         programs=prep,resize=resize,model=init,env=runtime(),events=total,batch=1,warm=10,
         boundary="PIL RGB to host alarm and positive 2048 ordered pixel ids. Excludes logging and IO."))

if __name__=="__main__":
    main()
