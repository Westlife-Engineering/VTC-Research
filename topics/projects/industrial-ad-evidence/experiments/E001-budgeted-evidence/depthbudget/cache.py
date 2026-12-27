"""D36f. Full-depth decision first, earlier report only when worth acquiring."""
import json,sys
from dataclasses import dataclass
import numpy as np
import torch
from accelerated.bench import timed
from accelerated.static import Capture
from common import OUT,expired,parent_file,save
from contrast.score import P
from depthbudget.design import Arm,data,derive,ranks
from depthbudget.dense import need,evaluate
from depthbudget.serve import Graph,Pipeline,definitions,verify
from evidence.verify import groups
from fastpixels import device_rgb,prepare,resize
from reviewpath.cpu import Review
from roles.data import load_rgb
from scorecard import parents,read
from smalltower.encoder import Small
from smalltower.stream import cycle,request
from timing import observe


@dataclass(frozen=True)
class Link(Arm):
    @property
    def last(self):
        if self.side==280:
            return self.route[-3:]+".far32.12"
        if self.route=="cache9":
            return "784.far32.9"
        return "784.far32.11"


def plans():
    v=[Arm(s,12,"g2" if s==280 else "far32") for s in (280,588,672,784)]
    v+=[Arm(588,12,"g2"),Arm(784,9,"far32"),Arm(784,11,"far32")]
    v+=[Arm(588,11,"far32"),Arm(672,11,"far32")]
    v+=[Arm(784,d,"far32","r15","need") for d in (9,11)]
    v+=[Link(784,12,"far32","only",k) for k in ("cache9","cache11","always11","blank11","draw11")]
    v+=[Link(280,12,"g2","r15",u+str(s)) for s in (588,784) for u in ("need","positive")]
    v+=[Link(280,12,"g2","r15",u+"784") for u in ("first","draw","back")]
    return {a.name:a for a in v}


def labels(job,p):
    ids,raw,pair,where=data(p,job)
    with np.load(parent_file(read(job)["job"],p+".loc.npz")) as f:
        where["280.g2.12"]=f["280b12.VH.ix"][16:len(ids)]
    return ids,raw,pair,where


def actions(a,flag,req,rank):
    if a.route=="draw11":
        return rank<flag.sum(-1,keepdims=True)
    if a.route=="draw784":
        # Keep mandatory calls. Permute the supplemental count over other items.
        ix=np.where(req,len(rank)+rank,rank).argsort(-1).argsort(-1)
        return req|(ix<(flag&~req).sum(-1,keepdims=True))
    if a.route in ("cache9","cache11"):
        return flag
    if a.route=="always11":
        return np.ones_like(flag)
    if a.route.startswith("positive") or a.route=="back784":
        return req|flag
    return req


def oracle(a,raw,p):
    cut,_,x,z,flag,req=derive(a,raw)
    call=actions(a,flag,req,ranks(p,len(x))[0])
    report=np.zeros_like(call) if a.route=="first784" else call
    return cut,flag,call,report,np.where(call,z,x)


class Hold:
    """Save one transient activation without normalizing it until requested."""
    def __init__(self,tower,step):
        self.tower=tower
        self.step=step
        self.input=torch.zeros((784,784,3),device="cuda",dtype=torch.uint8)
        self.graph=Capture(self.encode,torch.cuda.Stream())
        self.norm=Capture(lambda:self.tower.tap(self.graph.out[2],784),torch.cuda.Stream())

    def encode(self):
        t=self.tower
        x=t.network.embeddings(t.normalize(self.input))
        for depth,layer in enumerate(t.network.encoder.layer,1):
            x=layer(x)[0]
            if depth==3:
                third=t.tap(x,784)
            if depth==self.step:
                keep=x
        return third,t.tap(x,784),keep

    def run(self,rgb):
        self.input.copy_(resize(rgb,784))
        return self.graph()[:2]


class Cached(Pipeline):
    def call(self,img,k,draw):
        a=self.arms[k]
        if type(a) is Arm:
            return self.serve(img,k,False)
        rgb=device_rgb(img)
        t=self.cuts[k]
        if a.side==280:
            third,h=self.graphs[280,12].run(rgb)
        else:
            held=self.hold[9 if a.route=="cache9" else 11]
            third,h=held.run(rgb)
        first=self.read(h,a.first)
        value=first["z"]
        if a.side==280:
            extra=need(value,t,"r15") or ((a.route.startswith("positive") or a.route=="back784") and value>t)
        else:
            extra=a.route=="always11" or (a.route!="blank11" and value>t)
        if a.route.startswith("draw"):
            extra=bool(draw)
        second=third_read=None
        report=bool(extra) and a.route!="first784"
        if extra:
            if a.side==280:
                if a.route=="back784":
                    third,h=self.hold[11].run(rgb)
                else:
                    t_next,h_next=self.graphs[int(a.route[-3:]),12].run(rgb)
                    if report:
                        third,h=t_next,h_next
            else:
                h=held.norm()
            second=self.read(h if report else h_next,a.last)
            if a.mode=="r15":
                value=float(evaluate(value,second["z"],a.mode))
        flag=bool(value>t)
        center=shape=pixels=None
        if flag:
            k2=a.last if report else a.first
            take=second if report else first
            if a.route=="back784":
                k2="784.far32.11"
                h=self.hold[11].norm()
                take=third_read=self.read(h,k2)
            center,shape,pixels=self.display(k2,take["ix"],third,h)
        return dict(first=first,second=second,third_read=third_read,called=bool(extra),last=report,flag=flag,
                    score=value,cut=float(t),center=center,shape=shape),pixels


def measure(p,job,arms,graphs,hold,review,pilot,log):
    ids,raw,pair,where=labels(job,p)
    rows,h,g,refs=groups(p)
    assert ids==[r["id"] for r in rows]
    with np.load(parent_file(read(read(job)["job"])["fit"],p+".models.npz")) as f:
        head=f["VH.weight"],f["VH.bias"]
    reference=[device_rgb(load_rgb(r)) for r in refs]
    train=[device_rgb(load_rgb(r)) for r in rows[:16]]
    engine,bank=timed(lambda:Cached({k:a for k,a in arms.items() if type(a) is Arm},graphs,review,reference,head))
    engine.arms=arms
    engine.hold=hold
    vals,fit=timed(lambda:engine.setup(train))
    del reference,train
    for k,v in vals.items():
        np.testing.assert_allclose(raw[k][:16],v,rtol=0,atol=3.e-6)
    dev=rows[16:36] if pilot else rows[16:]
    images=[load_rgb(r) for r in dev]
    expected={k:oracle(a,raw,p) for k,a in arms.items()}
    base=torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs],train=vals,base=base,bank=bank,setup=fit))
    seen={};count=0
    for phase,order,idx in cycle(dev,tuple(arms),p):
        for k in order:
            for i in idx:
                expired()
                draw=expected[k][2][i] if arms[k].route.startswith("draw") else False
                (out,arr),stats=request(lambda img:engine.call(img,k,draw),images[i])
                reported=where
                if arms[k].route=="back784":
                    if out["flag"]:
                        assert out["called"]
                        tag="784.far32.11"
                        d=out["third_read"]
                        assert d["ix"]==pair[tag][i+16].tolist() and abs(d["raw"]-raw[tag][i+16])<3.e-6
                        reported={**where,arms[k].last:where[tag]}
                    else:
                        assert out["third_read"] is None
                dig=verify(out,arr,arms[k],expected[k],i,raw,pair,reported)
                assert seen.setdefault((k,i),(out,dig))==(out,dig)
                print(json.dumps(dict(**out,**stats,arm=k,product=p,id=dev[i]["id"],index=i,
                     above_mib=stats["peak_mib"]-base,phase=phase,sha=dig),allow_nan=False),file=log)
                count+=1
            log.flush()
        print(p,phase,count,flush=True)
    return count


@torch.inference_mode()
def main():
    asset,job=parents()[:2]
    arms=plans()
    pilot="pilot" in sys.argv
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,load=timed(lambda:Small(asset))
        _,prep=timed(lambda:prepare((280,588,672,784)))
        graphs={};cost={}
        for s,d,key in definitions({k:a for k,a in arms.items() if type(a) is Arm}).values():
            if (s,d) not in graphs:
                graphs[s,d],cost[f"{s}.{d}"]=timed(lambda:Graph(tower,s,d,d!=12))
        hold={}
        for d in (9,11):
            hold[d],cost[f"keep{d}"]=timed(lambda:Hold(tower,d))
        count=sum(measure(p,job,arms,graphs,hold,review,pilot,log) for p in (P[:1] if pilot else P))
    assert count==(50 if pilot else 1072)*len(arms)
    save("summary.json",dict(source=job,asset=asset,arms=list(arms),pilot=pilot,load=load,prep=prep,
                             graphs=cost,review=review.meta,checks=count))

if __name__=="__main__":
    main()
