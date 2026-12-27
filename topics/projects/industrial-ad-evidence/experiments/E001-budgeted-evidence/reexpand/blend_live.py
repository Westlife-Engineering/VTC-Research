"""DINO62e. Simultaneous field bounds with one tower and two bank lookups."""
from dataclasses import dataclass
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import timed
from common import OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from mapfusion.subpixel import move,SUB
from reexpand.audit import account
from reexpand.blend import blend
from reexpand.blend_bank import FieldBank
from reexpand.core import apply
from reexpand.exit_live import dense as controls
from reexpand.propose import Tap
from reexpand.service import Service,benchmark
from reexpand.sharedkey import LINKS,name
from reexpand.stage import Route,Stage
from reviewpath.cpu import Review
from reviewpath.live import style
from scorecard import read,parents
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.features import quantize
from subpatch.service import local_features
from timing import observe


def basic(d):
    return Route(784,d,3,d,392,"mean")


def rename():
    return {"b"+str(i):basic(i).name for i in (10,11,12)}


CONTROLS=["s672.b11","s784.b11",basic(10).name,basic(11).name,basic(12).name,
          "map.7.11","map.10.11","map.11.12"]


@dataclass(frozen=True)
class Dual:
    rule:str
    link:tuple
    side=784
    begin=3

    @property
    def name(self):
        return name(self.rule,self.link)

    @property
    def depth_cost(self):
        return basic(self.link[-1]).depth_cost

    @property
    def attention_cost(self):
        return basic(self.link[-1]).attention_cost


def plan(jobs):
    new,source,medium,shared=jobs
    assert read(new)["source"]==source and read(shared)["old"]==new and read(medium)["sources"][0]==source
    assert read(new)["fold"]==0 and all(not read(v)["probe"] for v in jobs)
    return {Route(588,12):source,Route(672,11):medium,Route(784,11):source,
            **{basic(d):new for d in (10,11,12)},
            **{Dual(rule,t):shared if rule=="image" else new for t in LINKS for rule in ("map","image","add")}}


def dense(p,choices,ids,refids):
    data=controls(p,{r:j for r,j in choices.items() if not r.begin},ids,refids)
    for job in dict.fromkeys(j for r,j in choices.items() if r.begin):
        m=read(job,p+".json")
        assert m["ids"]==ids and m["refs"]==refids
        with np.load(parent_file(job,p+".npz")) as f:
            for r,j in choices.items():
                if j!=job:
                    continue
                stem=r.name if isinstance(r,Dual) else "b"+str(r.stop)
                data[r.name]=(*(f[stem+"."+k] for k in ("s","ix","point","near","third")),f["support"])
    return data


class PairStage(Stage):
    def __init__(self,tower,r):
        self.dual=r
        super().__init__(tower,basic(r.link[-1]))

    def encode(self,pixels):
        t=self.tower
        x=apply(t.network,t.network.embeddings(t.normalize(pixels)),0,3)
        h=t.tap(x,784)
        q=F.normalize(h.float(),dim=-1)
        vals=torch.bmm(q,self.early.transpose(1,2)).view(784,4,8,4)
        vals.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        raw=(1-vals.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(raw)
        z,saved=self.layout.fold(x,fine,outer,phase)
        begin=3
        feats={}
        for d in self.dual.link:
            z=apply(t.network,z,begin,d)
            feats[d]=t.tap(self.layout.unfold(z,saved,fine,outer),784)
            begin=d
        if self.dual.rule=="add":
            v=blend(feats,self.dual.link)
        else:
            v=torch.stack(tuple(feats.values()))
        return v,h,fine

    def build(self,refs,early=None):
        if self.dual.rule=="add":
            return super().build(refs,early)
        self.early.copy_(early)
        data=[];keep=[]
        for i,rgb in enumerate(refs):
            self.exclude[i]=True
            f,_,ix=upload(self,rgb)
            data.append(f.clone())
            keep.append(ix.clone())
            self.exclude[i]=False
        banks=[PeakBank(torch.stack([u[j] for u in data]),784) for j in (0,1)]
        return FieldBank(banks,self.dual.rule),torch.stack(keep)


class Actor(Service):
    def report(self,z,h3,r):
        bank=self.banks[r][0]
        if not isinstance(bank,FieldBank):
            return super().report(z,h3,r)
        x,y=F.normalize(z.float().view(-1,384),dim=1).chunk(2,dim=0)
        value,ids,work,rounds=bank.complete(x,y)
        score,i,j=torch.cat((value[None],ids.double())).cpu().tolist()
        mu,sd,cut=self.norm[r]
        flag=score>cut
        point=shape=pixels=near=t=None
        if flag:
            tab=self.tab[r.side]
            near=bank.local(x,y,ids,tab).cpu().numpy()
            work+=18
            pos=tab[1].index_select(0,ids)
            t=F.normalize(h3.view(-1,384).index_select(0,pos).float(),dim=1).half().cpu().numpy()
            f=local_features("VH",(near.astype(float)-mu)/sd,None,t.astype(float))
            delta=quantize(f@self.head[0]+self.head[1])
            n=r.side//14
            point=move(np.array((int(i),int(j))),n,delta).tolist()
            shape=style(point,n*SUB,"inverse")
            pixels=self.review(point,n*SUB,shape)
        costs=self.cost[r]
        tile=bank.step
        lookup=2*8*costs["queries"]*(work+4*tile**2)
        out=dict(flag=flag,score=score,ix=[int(i),int(j)],cut=cut,side=r.side,center=point,
               style=shape,called=False,size=8,rounds=rounds,work=work,tile=tile,
               full=rounds==3,dots=lookup+costs["early"],lookup=lookup,**costs)
        return out,pixels,near,t


def check(v,r):
    if isinstance(r,Route):
        return account(v,r)
    basic_route=basic(r.link[-1])
    if r.rule=="add":
        return account(v,basic_route)
    assert v["lookup"]%2==0 and v["dots"]==v["early"]+v["lookup"]
    one=account(dict(v,lookup=v["lookup"]//2,dots=v["early"]+v["lookup"]//2),basic_route)
    one.update(full_queries=2*one["full_queries"],dots=2*one["dots"]-v["early"],
               local_dots=2*one["local_dots"]-v["early"])
    return one


def compile_stages(t,choices):
    return {r:PairStage(t,r) if isinstance(r,Dual) else Stage(t,r) for r in choices},{3:Tap(t,3)}


@torch.inference_mode()
def main():
    jobs=parents()[:4]
    cfg=read(jobs[0])
    probe="probe" in sys.argv
    choices=plan(jobs)
    products=P[:1] if probe else P
    review=Review()
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        t,init=timed(lambda:Small(cfg["asset"]))
        _,resize=timed(lambda:prepare([588,672,784]))
        (stages,taps),prep=timed(lambda:compile_stages(t,choices))
        count=sum(benchmark(p,choices,stages,taps,cfg["fit"],review,probe,log,dense,Actor) for p in products)
    assert count==len(stages)*(30 if probe else 1072)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],probe=probe,products=products,
         keys=[r.name for r in stages],compiler=review.meta,programs=prep,resize=resize,model=init,
         env=runtime(),events=count,batch=1,warm=10,boundary="Host RGB to alarm and positive ordered 2048 pixels. T16."))


if __name__=="__main__":
    main()
