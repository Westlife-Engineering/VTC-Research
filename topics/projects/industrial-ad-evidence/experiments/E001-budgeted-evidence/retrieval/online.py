"""P23. A partial bank, fixed candidates per tile, and exact fallback.

One call starts with the current GPU raster and ends with two host scalars.
The second scalar reports if a full recomputation was needed. Top two mean
is certified in the arithmetic of the subqueries; FP32 GEMM shape changes
are measured separately against the single dense multiply.
"""
from itertools import product
import json,time
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from accelerated.static import lookup
from common import expired,save,OUT,sha
from contrast.standalone import VisualOnly
from evidence.verify import groups
from retrieval.score import P,load
from roles.data import load_rgb
from scorecard import parents,read,table,metric,dump_metrics
from synth.blocked import BlockBank
from timing import observe,stat
from vision.analyze import reduce

DEPTHS=(8,12,20)
SHAPES=((1,2),(1,4),(1,8),(2,4))
REPEAT=2


def dense(bank,x):
    z=bank(x)
    return float(z.topk(2).values.double().mean()),False


class Short:
    def __init__(self,bank,prefix,remainder,k):
        self.full=bank
        self.a=prefix
        self.b=remainder
        self.k=k
        self.tile=torch.arange(4,device=bank.keys.device)[:,None]
        assert self.a.shape==self.b.shape==self.full.shape==(196,4,1280)
        self.mask=bank.far.squeeze(2).squeeze(-1)

    def bounds(self,x):
        # Exact per-query-subpatch bounds after a subset of templates.
        raw,_=lookup(self.a,x)
        v,at=raw.amax(-1).topk(self.k+1,dim=1)
        high=v[:,self.k].amax()
        ix=at[:,:self.k]
        prev=raw[self.tile,ix]
        slots=self.a.order.view(4,49)[self.tile,ix].flatten()
        y=F.normalize(x.index_select(0,slots).float().reshape(-1,1280),dim=-1)
        dots=torch.bmm(y.view(4,-1,1280),self.b.keys.transpose(1,2))
        mask=self.mask[self.tile,ix]
        data=dots.view(4,self.k,4,81,-1)
        val=1-data.masked_fill_(mask[:,:,None,:,None],-torch.inf).amax((-2,-1))
        first=torch.minimum(val,prev).amax(-1).flatten().topk(2).values
        return torch.cat([first,high.view(1)])

    def __call__(self,x):
        a,b,limit=self.bounds(x).tolist()
        if b<limit:
            return dense(self.full,x)[0],True
        return .5*(a+b),False


def raster(layout,r):
    s=layout.begin(load_rgb(r))
    for j in DEPTHS:
        yield layout.advance(s,j).raster()


def arrange(layout,refs,greedy):
    data=[list(raster(layout,r)) for r in refs]
    result={}
    for j,x in zip(DEPTHS,zip(*data,strict=True),strict=True):
        templates=F.normalize(torch.stack(x).float(),dim=-1)
        full=BlockBank(templates,7)
        arms={"full":lambda x,b=full:dense(b,x)}
        seq=templates[greedy[str(j)]]
        for r in (1,2):
            a,b=BlockBank(seq[:r],7),BlockBank(seq[r:],7)
            for u,k in SHAPES:
                if u==r:
                    arms[f"r{r}.k{k}"]=Short(full,a,b,k)
        result[j]=arms
    return result


def timed(fn,x):
    start=time.perf_counter_ns()
    score,fallback=fn(x)
    ns=time.perf_counter_ns()-start
    return score,fallback,ns


@torch.inference_mode()
def study(arms,configure,task,strict):
    ctrl,p20,p21,p22=parents()[:4]
    assert read(p22)["p21"]==p21 and read(p21)["source"]==p20
    index=read(p20)["index"]["7B"]
    layer=Layout(VisualOnly(read(ctrl)["source"],"7B"),392)
    logs=[];setup={}
    with (OUT/"predictions.jsonl").open("x") as f,observe():
        for p in P:
            expired()
            prior=read(p21,p+".json")
            name,m,rows,h,g,d,cfg=load(index[p])
            assert (name,m)==(p,"7B") and prior["ids"]==[r["id"] for r in rows[16:]]
            greedy=prior["detail"][m]["greedy"]
            banks,info=configure(layer,groups(p)[3],greedy)
            setup[p]=info
            assert list(banks)==list(DEPTHS) and all(set(fns)==set(arms) for fns in banks.values())
            for j,x in zip(DEPTHS,raster(layer,rows[0]),strict=True):
                for _ in range(6):
                    for fn in banks[j].values():
                        fn(x)
            for i in sorted(range(16,len(rows)),key=lambda i:sha(("P23/"+rows[i]["id"]).encode())):
                expired()
                for j,x in zip(DEPTHS,raster(layer,rows[i]),strict=True):
                    expect=float(reduce(d[i,j-1].min(-1).max(-1),2))
                    plan=sorted(arms,key=lambda k:sha((str(j)+rows[i]["id"]+k).encode()))
                    for turn in range(REPEAT):
                        torch.cuda.synchronize()
                        for arm in (plan if turn==0 else reversed(plan)):
                            val,fallback,ns=timed(banks[j][arm],x)
                            assert np.isfinite(val)
                            if arm in strict or fallback:
                                assert val==expect
                            row=dict(id=rows[i]["id"],product=p,depth=j,arm=arm,turn=turn,ns=ns,
                                    score=val,fallback=fallback,control=expect,err=abs(val-expect))
                            logs.append(row)
                            f.write(json.dumps(row)+"\n")
            f.flush()
            del banks
            print(p,len(logs),torch.cuda.max_memory_allocated()/2**20)
    assert len(logs)==506*len(DEPTHS)*len(arms)*REPEAT
    result=[];metrics=[]
    for j,arm in product([0,*DEPTHS],arms):
        s=[r for r in logs if (not j or r["depth"]==j) and r["arm"]==arm]
        def sub(rows):
            return stat([r["ns"]/1.e6 for r in rows])
        ns=sub(s)
        assert len(s)%REPEAT==0
        first=[r for r in s if not r["turn"]]
        last=[r for r in s if r["turn"]]
        assert all((a["id"],a["depth"],a["score"],a["fallback"])==(b["id"],b["depth"],b["score"],b["fallback"])
                   for a,b in zip(first,last,strict=True))
        u=[r for r in s if not r["fallback"]]
        result.append(dict(depth=j,arm=arm,items=len(first),fallback=sum(r["fallback"] for r in first),
                changed=sum(r["err"]>0 for r in first),largest=max(r["err"] for r in first),
                forward=sub(first)["mean_ms"],reverse=sub(last)["mean_ms"],
                fast_mean=sub(u)["mean_ms"] if u else None,**ns))
        if not j:
            print(result[-1])
            metrics.append(metric(task,"six-dev",arm,"lookup_mean",ns["mean_ms"],"ms","lookup.csv"))
    table("lookup.csv",result)
    dump_metrics(metrics)
    save("summary.json",dict(n=506,depths=DEPTHS,repeats=REPEAT,arms=arms,p20=p20,p21=p21,p22=p22,
         boundary="B1 resident visual raster to host top-two mean. Eager except explicit graph arms. No RGB, tower, bank setup or model load.",
         order="Stable item/key hash with exact reversal on second pass. Warm up each product on first trainfit image.",
         peak_mib=torch.cuda.max_memory_allocated()/2**20,requests=len(logs),setup=setup))


def main():
    arms=["full"]+[f"r{r}.k{k}" for r,k in SHAPES]
    study(arms,lambda *args:(arrange(*args),{}),"P23",{"full"})


if __name__=="__main__":
    main()
