"""L13. Direct timing of one context at a time, no ground-truth contexts used for approximations."""
import argparse
import torch

from common import PRODUCTS,OUT,save,read_jsonl
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
import timing
from windows.check import bank_for
from windows.early import prepare,advance,rotary,take,put
from windows.halo import ranked,mixed
from windows.kv import cached,background,attention_mask,project,variant
from windows.runtime import dispatch
from windows.small import Compare,Edge

ARMS=["fixed.23@560","own","pooled","per_window","repeat","compress","normal","cache"]


class Instance:
    def __init__(self,e):
        self.e=e
        self.bank={}
        self.params={}
        self.memory={}
        self.mask=attention_mask(576,27,e.device,torch.half)

    def prepare(self,arms):
        e=self.e
        for p in PRODUCTS:
            refs,_=data(p)
            self.bank[p,560,23]=Edge(bank_for(e,refs,560,(23,))[23],560)
            self.params[p]=prepare(e,refs,(8,23))
            normal=self.params[p][1]
            st=packed.start(e,load_rgb(refs[0]),672)
            _,k,v=project(e.vi.blocks[15],normal,st.rotary)
            self.memory[p]=k.contiguous(),v.contiguous()

    def __call__(self,arm,p,image,fit):
        if arm=="fixed.23@560":
            return Compare.__call__(self,arm,p,image,fit)
        e=self.e
        banks,normal,delta,_=self.params[p]
        st=packed.start(e,image,672)
        packed.advance(e,st,8)
        a=banks[8].lookup(st.x)
        ids=ranked(a,9)
        rot=rotary(st,ids)
        x=advance(e,take(st.x,ids),rot,8,15)
        mod=e.vi.blocks[15]
        if arm=="cache":
            out=cached(mod,x,rot,ids,self.memory[p])
        else:
            source=normal if arm=="normal" else (st.x.float()+delta).half()
            whole=put(source,ids,x)
            rest=background(ids) if arm not in ("own","normal") else None
            kind=arm
            if arm in ("pooled","per_window"):
                # Avoid the redundant projection from the multi-arm quality graph.
                from windows.kv import mean_features
                whole=mean_features(whole,rest,arm)
                kind="own"
            q,k,v=project(mod,whole,st.rotary)
            out=variant("own" if arm=="normal" else kind,mod,x,take(q,ids),(k,v),None,ids,rest,whole,st.rotary,self.mask)
        b=banks[23].lookup(advance(e,out,rot,16,23),ids)
        heat=mixed(a,b,fit[p]["8"],fit[p]["23"],ids)
        return dict(side=672,n=576,k=0,ratio=0,vision_depth=23,top=6,references=8,lookups=2,
                    score=float(heat.flatten().topk(6).values.mean()),patch_blocks=8*2304+15*576,
                    block16_projected=576 if arm=="cache" else 2304,block16_queries=576,
                    kv_slots=608 if arm=="compress" else 2304,active=9,lm_depth=0)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--all32",action="store_true")
    a=ap.parse_args()
    scored,first,pre1,pre2,*prior=parents()
    cuts={}; truth={}
    for p,pre in zip(PRODUCTS,(pre1,pre2),strict=True):
        old=read(first,p+".json")
        cuts[p]=old["scales"]
        newer=read(scored,p+".json")
        assert old["ids"]==newer["ids"] and read(pre)["product"]==p
        for r in read(pre,"predictions-560.json"):
            truth[ARMS[0],r["id"]]=r["score"]
        for arm in ARMS[1:]:
            vec=old["values"]["normal.23.mix"] if arm=="normal" else newer["values"][arm]
            for i,v in zip(old["ids"],vec,strict=True):
                truth[arm,i]=v
    if a.profile:
        return dispatch(cuts,Instance,ARMS)
    timing.measure(ARMS,8 if a.all32 else 4,request_factory=Instance,cuts=cuts)
    items=read_jsonl(OUT/"latency.jsonl")
    diff=[abs(r["score"]-truth[r["arm"],r["id"]]) for r in items]
    assert max(diff)<1e-10,max(diff)
    save("checked.json",dict(rows=len(items),max_abs=max(diff),same=sum(x==0 for x in diff)))


if __name__=="__main__":
    main()
