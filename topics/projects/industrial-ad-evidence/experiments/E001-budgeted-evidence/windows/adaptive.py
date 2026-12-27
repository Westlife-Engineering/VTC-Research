"""L16. Measure dynamic latency, including gating and synchronizing the chosen action."""
import argparse
import torch
from common import EXPAND,PRODUCTS,OUT,read_jsonl,paired,save
from evidence.memory import data
from kernels import packed
from scorecard import parents,read
from windows.allocation import decide
from windows.check import bank_for
from windows.early import prepare,advance,rotary,take,context
from windows.fulltime import measure
from windows.halo import mixed,ranked
from windows.small import Compare,Edge

ARMS=["fixed.23@560","fixed.23@588","stop","local","spread","spread.swap","full"]


DUAL_ARMS=["fixed.23@560","local","dual","dual.swap"]


def scenario(saved):
    return (DUAL_ARMS,"dual") if "dual" in saved["presets"] else (ARMS,"spread")


class Runner:
    def __init__(self,e,p):
        self.e=e
        self.product=p
        self.bank={}

    def bind(self,images,ids):
        self.indices={id(x):i for i,x in zip(ids,images,strict=True)}
        assert len(self.indices)==len(ids)

    def prepare(self,arms):
        p=self.product
        refs,_=data(p)
        for s in (560,588):
            if f"fixed.23@{s}" not in arms:
                continue
            self.bank[p,s,23]=Edge(bank_for(self.e,refs,s,(23,))[23],s)
        self.state=prepare(self.e,refs,(8,23))

    def __call__(self,arm,p,image,cfg):
        if "@" in arm:
            result=Compare.__call__(self,arm,p,image,cfg)
            result["action"]=-1
            return result
        banks,norm,delta,_=self.state
        e=self.e
        st=packed.start(e,image,672)
        extra={}
        if arm=="full":
            packed.advance(e,st,23)
            action=2
            lookups=1
        else:
            packed.advance(e,st,8)
            first=banks[8].lookup(st.x)
            lookups=1
            if arm!="stop":
                ids=ranked(first,9)
            if arm.startswith(("spread","dual")):
                outside=first.index_fill(0,ids,-torch.inf).amax().double()
                z=first.flatten().topk(6).values.double().mean()
                r,u=torch.stack([z,outside]).tolist()
                actual=decide("spread",r,u,cfg)
                if arm.startswith("dual"):
                    actual=min(1,actual)
                action=actual if not arm.endswith(".swap") else cfg["permuted"][self.indices[id(image)]]
                extra=dict(gate=actual,risk=r,outside=u)
            else:
                action=int(arm=="local")
        if action==2:
            if arm!="full":
                packed.advance(e,st,23)
                lookups+=1
            heat=banks[23].lookup(st.x)
        elif action==1:
            rot=rotary(st,ids)
            x=advance(e,take(st.x,ids),rot,8,15)
            y=context(e,"delta",st.x,None,x,ids,st.rotary,rot,norm,delta)
            after=banks[23].lookup(advance(e,y,rot,16,23),ids)
            fit=cfg["layers"]
            heat=mixed(first,after,fit["8"],fit["23"],ids)
            lookups+=1
        else:
            heat=first
        raw=float(heat.flatten().topk(6).values.double().mean())
        score=(raw-cfg["offsets"][action])/cfg["steps"][action]
        cost=8*2304+15*(0,576,2304)[action]
        return dict(score=score,n=576,side=672,k=0,ratio=0,vision_depth=23 if action else 8,
                    top=6,action=action,patch_blocks=cost,lookups=lookups,references=8,lm_depth=0,**extra)


def expected(p,alloc,small,other):
    refs,allrows=data(p)
    a=read(alloc,p+".json")
    assert a["ids"]==[r["id"] for r in allrows]
    cfg=dict(a["config"])
    controls={}
    actions={}
    for side,source in [(560,read(small)["index"][p]),(588,read(other)["index"][p]["588"])]:
        assert read(source)["references"]==[r["id"] for r in refs]
        pred=read(source,f"predictions-{side}.json")
        paired(pred,allrows)
        for r in pred:
            controls[f"fixed.23@{side}",r["id"]]=r["score"]
            actions[f"fixed.23@{side}",r["id"]]=-1
    arms,policy=scenario(a)
    for k in arms:
        if "@" in k:
            continue
        saved=a["presets"][k]
        for key,z,act in zip(a["ids"],saved["scores"],saved["actions"],strict=True):
            controls[k,key]=z
            actions[k,key]=act
    rows=[r for r in allrows if r["role"]=="dev"]
    cfg["permuted"]={r["id"]:actions[policy+".swap",r["id"]] for r in rows}
    return rows,cfg,controls,actions


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND)
    p=ap.parse_args().product
    rows,cfg,truth,actions=expected(p,*parents()[:3])
    arms,policy=scenario(read(parents()[0],p+".json"))
    measure(p,rows,cfg,truth,factory=Runner,arms=arms)
    logs=read_jsonl(OUT/"latency.jsonl")
    assert all(r["action"]==actions[r["arm"],r["id"]] for r in logs)
    assert all(r["gate"]==actions[policy,r["id"]] for r in logs if "gate" in r)
    save("actions.json",dict(verified=len(logs),gates=sum("gate" in r for r in logs)))


if __name__=="__main__":
    main()
