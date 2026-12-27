"""L09. Cost of sparse continuation through global block 16 under a pinned context policy."""
import argparse
import torch

from common import PRODUCTS,OUT,read_jsonl,save
from evidence.memory import data
from kernels import packed
from scorecard import parents,read
from synth.blocked import BlockBank
import timing
from windows.check import bank_for
from windows.early import prepare,advance,rotary,context,take
from windows.halo import ranked,mixed
from windows.runtime import dispatch

ARMS=["fixed.16@392","fixed.20@392","fixed.8","fixed.15","fixed.23","heat.only.15",
      "exact.23.only","crop.23.only","stale.23.only","normal.23.only","delta.23.only",
      "normal.23.mix","delta.23.mix"]


class Runner:
    def __init__(self,engine):
        self.e=engine
        self.params={}
        self.small={}

    def prepare(self,arms):
        for p in PRODUCTS:
            refs,_=data(p)
            self.params[p]=prepare(self.e,refs,(8,15,23))
            for k,z in bank_for(self.e,refs,392,(16,20)).items():
                self.small[p,k]=BlockBank(z,tile=7)

    def __call__(self,arm,p,image,fit):
        small=arm.endswith("@392")
        side=392 if small else 672
        e=self.e
        params,norm,diff,_=self.params[p]
        st=packed.start(e,image,side)
        fields=arm.split("@")[0].split(".")
        mode=fields[0]
        extra={}
        if mode=="fixed":
            depth=int(fields[1])
            packed.advance(e,st,depth,tile=0 if small else None)
            heat=self.small[p,depth](st.raster()) if small else params[depth].lookup(st.x)
            extra.update(lookups=1,patch_blocks=depth*(side//14)**2)
        else:
            packed.advance(e,st,8)
            base=st.x
            early=params[8].lookup(base)
            ids=ranked(early,9)
            rot=rotary(st,ids)
            truth=None
            if mode=="exact":
                truth=packed.advance(e,st,15).x
                current=take(truth,ids)
            else:
                current=advance(e,take(base,ids),rot,8,15)
            cost=8*2304+7*(2304 if mode=="exact" else 576)
            if mode=="heat":
                depth=15
            else:
                depth=23
                current=context(e,mode,base,truth,current,ids,st.rotary,rot,norm,diff)
                current=advance(e,current,rot,16,23)
                # Patch-block count refers to output rows. Projection and effective KV are separate.
                cost+=8*576
                extra.update(block16_projected=576 if mode=="crop" else 2304,block16_queries=576)
            heat=params[depth].lookup(current,ids)
            if fields[-1]=="mix":
                heat=mixed(early,heat,fit[p]["8"],fit[p][str(depth)],ids)
            extra.update(retained=9,lookups=2,patch_blocks=cost)
        top=2 if small else 6
        score=float(heat.flatten().topk(top).values.double().mean())
        return dict(side=side,n=(side//28)**2,k=0,ratio=0,vision_depth=depth,lm_depth=0,
                    top=top,references=8,score=score,**extra)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--offset",type=int,default=0)
    a=ap.parse_args()
    early,sim,*prior=parents()
    truth={}; cuts={}
    for p in PRODUCTS:
        info=read(early,p+".json")
        baseline=read(sim,p+".json")
        assert info["ids"]==baseline["ids"]
        cuts[p]=info["scales"]
        for arm in ARMS:
            vec=baseline["values"][arm+".k2"] if "@392" in arm else info["values"][arm]
            for i,v in zip(info["ids"],vec,strict=True):
                truth[arm,i]=v
    if a.profile:
        return dispatch(cuts,Runner,ARMS)
    timing.measure(ARMS,4,request_factory=Runner,cuts=cuts,offset=a.offset)
    records=read_jsonl(OUT/"latency.jsonl")
    error=[abs(r["score"]-truth[r["arm"],r["id"]]) for r in records]
    assert max(error)<1e-10,max(error)
    save("checked.json",dict(rows=len(records),same=sum(x==0 for x in error),max_abs=max(error)))


if __name__=="__main__":
    main()
