"""D39c. Live single-item allocation with D36j's unchanged encoding and mandatory report."""
import sys
import json
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT, save, parent_file, expired, sha
from contrast.score import P
from depthbudget.early import EarlyReport, VIEWS, MID, targets, policies as standard, verify as validate
from depthbudget.design import ranks, shapes
from depthbudget.serve import Graph
from evidence.verify import groups
from fastpixels import device_rgb, prepare
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents, read
from smalltower.encoder import Small
from smalltower.stream import request, cycle
from timing import observe

ARMS = ("fixed588","fixed11","fixed12","mixed","high11","far11","axis11","drawAxis11","only11")


def policies(p, raw, pair, where, neg=None):
    result = standard(p,raw,pair,neg)
    low = result["mixed"]
    # Only the offline assignment for the randomized control and verification use this table.
    early = low["early"]
    select = np.array([shapes(z,300)=="axis" for z in where["mix"]]) & early
    order = ranks(p, early.shape[-1])[0]
    rank = np.where(early,order,len(order)+order).argsort(-1).argsort(-1)
    replay = rank < select.sum(-1,keepdims=True)
    assert np.all(~replay | early)
    for arm,extra in (("axis11",select),("drawAxis11",replay)):
        result[arm] = dict(low,extra=extra,call=low["req"]|extra,kind=np.where(extra,MID,low["kind"]))
    return result


class Display(EarlyReport):
    def present(self,*args):
        if self.proposal is None:
            self.proposal = super().present(*args)
        return self.proposal

    def decide(self,low,orig,first,far,t,engine):
        assert engine is self
        points,_ = self.present(low,orig,first,far,True)
        self.wide_mix = shapes(points,300) == "axis"
        return self.wide_mix if self.reassigned is None else self.reassigned

    def call(self,img,arm,draw=None):
        self.proposal = None
        self.wide_mix = None
        self.reassigned = draw
        hook = self.decide if arm in ("axis11","drawAxis11") else None
        assert (draw is not None)==(arm=="drawAxis11")
        try:
            row,pixels = super().call(img,arm,hook=hook)
            row.update(proposal=self.proposal[0] if self.proposal is not None else None,wide_mix=self.wide_mix)
            return row,pixels
        finally:
            self.proposal = self.wide_mix = self.reassigned = None


def verify(v,arm,j,raw,pair,where,expected):
    validate(v,arm,j,raw,pair,where,expected)
    if arm not in VIEWS and v["early"] and arm in ("axis11","drawAxis11"):
        assert v["proposal"]==where["mix"][j].tolist()
        assert v["wide_mix"]==expected["axis11"]["extra"][j]
    else:
        assert v["wide_mix"] is None


# Keep D36j event order, calibration, graph inventory and timing boundaries.
def measure(p,job,source,graphs,review,pilot,log,profile):
    ARMS,Display,policies,verify,draw_arm=profile
    ids,raw,pair,where=targets(p,job,source)
    rows,_,_,refs=groups(p)
    assert ids==[r["id"] for r in rows]
    with np.load(parent_file(read(read(job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    keys=[device_rgb(load_rgb(r)) for r in refs]
    fit=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,bank=timed(lambda:Display(VIEWS,graphs,review,keys,head))
    vals,setup=timed(lambda:engine.setup(fit))
    del keys,fit
    for k,v in vals.items():
        np.testing.assert_allclose(v,raw[k][:16],rtol=0,atol=3.e-6)
    dev=rows[16:36] if pilot else rows[16:]
    images=[load_rgb(r) for r in dev]
    expected=policies(p,raw,pair,where)
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,train=vals,refs=[r["id"] for r in refs],bank=bank,setup=setup,base=base))
    seen={};count=0
    for phase,order,idx in cycle(dev,ARMS,p):
        for arm in order:
            for i in idx:
                expired()
                draw=expected[arm]["extra"][i] if arm==draw_arm else None
                (v,arr),stats=request(lambda img:engine.call(img,arm,draw),images[i])
                verify(v,arm,i,raw,pair,where,expected)
                assert (arr is not None)==v["flag"]
                v["sha"]=sha(arr.tobytes()) if arr is not None else None
                assert seen.setdefault((arm,i),v)==v
                print(json.dumps(dict(**v,**stats,arm=arm,phase=phase,product=p,index=i,id=dev[i]["id"],
                                above_mib=stats["peak_mib"]-base),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main(profile=(ARMS,Display,policies,verify,"drawAxis11")):
    ARMS=profile[0]
    asset,job,source=parents()[:3]
    pilot="pilot" in sys.argv
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare((280,588,784)))
        graphs,make=timed(lambda:{(a.side,a.depth):Graph(t,a.side,a.depth,False) for a in VIEWS.values()})
        n=sum(measure(p,job,source,graphs,review,pilot,log,profile) for p in (P[:1] if pilot else P))
    assert n==len(ARMS)*(50 if pilot else 1072)
    save("summary.json",dict(source=job,anchor=source,asset=asset,pilot=pilot,arms=ARMS,checks=n,
                             load=load,prep=prep,graphs=make,review=review.meta))

if __name__=="__main__":
    main()
