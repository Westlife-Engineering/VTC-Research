"""D61d. One-slot service with a separate, one-bit simulated observer for each request."""
from time import perf_counter_ns
import json
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,save,expired,sha,parent_file
from contrast.score import P
from depthbudget.early import EarlyReport,VIEWS
from depthbudget.design import shapes
from depthbudget.serve import Graph
from evidence.verify import groups,mask_pixels
from fastpixels import device_rgb,prepare
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.stream import request,cycle
from timing import observe

ARMS=("mixed","high11","prepaid","zoom","mixed32","zoom32")


def grid(ids):
    cells=(ids//8192)*128+(ids%1024)//8
    j=np.unique(cells,return_index=True)[1]
    return cells[np.sort(j)[:32]]


def monitor(mask,goal):
    """Keep both partial counts and truth private to the observer."""
    observed=0
    def stop(block):
        nonlocal observed
        y,x=divmod(int(block),128)
        observed+=int(mask[y*8:y*8+8,x*8:x*8+8].sum())
        return observed>=goal
    return stop


class Service(EarlyReport):
    def __init__(self,views,graphs,review,refs,head):
        self.materialize=review
        super().__init__(views,graphs,review,refs,head)
        # Resolve the method on the class without an instance -> bound method -> instance cycle.
        del self.review

    def review(self,points,n,shape):
        key=(tuple(points),n,shape)
        if self.key!=key:
            self.buffer=self.materialize(points,n,shape)
            self.key=key
        return self.buffer

    def present(self,*args):
        if self.proposal is None:
            self.proposal=super().present(*args)
        return self.proposal

    def reveal(self,blocks):
        before=perf_counter_ns()
        for k in blocks:
            self.visited.append(int(k))
            if self.stop(k):
                self.done=True
                break
        self.sensor+=perf_counter_ns()-before

    def decide(self,low,orig,first,far,t,engine):
        assert self is engine
        pair,_=self.present(low,orig,first,far,True)
        self.low=self.review(pair,300,shapes(pair,300))
        self.tiles=grid(self.low)
        if self.arm!="prepaid":
            self.reveal(self.tiles[:8])
            if self.done:
                return False
        self.started=perf_counter_ns()
        return True

    def invoke(self,img,arm,stop):
        self.key=self.proposal=self.low=self.tiles=self.started=None
        self.stop=stop
        self.sensor=0
        self.visited=[]
        self.done=False
        self.arm=arm
        hook=self.decide if arm in ("prepaid","zoom","zoom32") else None
        row,pixels=super().call(img,"high11" if arm=="high11" else "mixed",hook=hook)
        extra=0 if self.started is None else perf_counter_ns()-self.started
        if row["flag"] and not self.done:
            dst=grid(pixels)
            if self.tiles is not None:
                first=self.tiles[:8]
                plan=np.r_[first,dst[~np.isin(dst,first,assume_unique=True)]][:32]
            else:
                plan=dst
            self.reveal(plan[len(self.visited):])
        return row,pixels,self.low,self.visited,self.done,self.sensor,extra


def run(p,asset_job,graphs,review,log):
    rows,_,_,refs=groups(p)
    with np.load(parent_file(read(read(asset_job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    keys=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,bank=timed(lambda:Service(VIEWS,graphs,review,keys,head))
    values,setup=timed(lambda:engine.setup(train))
    del keys,train
    dev=rows[16:]
    images=[load_rgb(r) for r in dev]
    masks=[]
    for r in dev:
        assert r["role"]=="dev"
        m=np.zeros((1024,1024),np.uint8)
        if r["label"]:
            m[mask_pixels(r["mask_path"],r["mask_sha256"])]=1
        masks.append(m)
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=[r["id"] for r in rows],train=values,refs=[r["id"] for r in refs],
                        bank=bank,setup=setup,base=base))
    seen={};n=0
    for phase,order,idx in cycle(dev,ARMS,p):
        for arm in order:
            for i in idx:
                expired()
                stop=monitor(masks[i],32 if arm.endswith("32") else 1)
                payload,stats=request(lambda img:engine.invoke(img,arm,stop),images[i])
                v,arr,low,viewed,found,sensor,extra=payload
                assert len(viewed)==len(set(viewed))<=32
                assert (arr is not None)==bool(viewed)==v["flag"]
                assert not v["flag"] or found or len(viewed)==32
                v.update(sha=None if arr is None else sha(arr.tobytes()),
                         low=None if low is None else sha(low.tobytes()),seen=viewed,found=found)
                assert seen.setdefault((arm,i),v)==v
                print(json.dumps(dict(**v,**stats,arm=arm,phase=phase,product=p,index=i,id=dev[i]["id"],
                                      above_mib=stats["peak_mib"]-base,sensor_ms=sensor/1.e6,supplement_ms=extra/1.e6),
                                 allow_nan=False),file=log)
                n+=1
            log.flush()
        print(p,phase,n,flush=True)
    return n


@torch.inference_mode()
def main():
    asset,job=parents()[:2]
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare((280,588,784)))
        graphs,make=timed(lambda:{(a.side,a.depth):Graph(t,a.side,a.depth,False) for a in VIEWS.values()})
        n=sum(run(p,job,graphs,review,log) for p in P)
    assert n==len(ARMS)*1072
    save("summary.json",dict(inputs=parents(),arms=ARMS,checks=n,load=load,prep=prep,graphs=make,review=review.meta))


if __name__=="__main__":
    main()
