"""L04. Timed requests and independent CPU-side dispatch traces on device-resident banks."""
import argparse
from collections import Counter
import numpy as np
import torch

import common
from engine import Engine
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
import timing
from windows.check import bank_for
from windows.halo import Halo,ranked,mixed
from windows.local import local,lattice


ARMS=["fixed.16@392","fixed.20@392","fixed.16@672","fixed.20@672","fixed.23@672",
      "middle.9.23.mix@672","heat.4.23.mix@672","heat.9.23.mix@672","dense.9.23.mix@672"]


def block_bank(base):
    """D12 keeps a duplicated edge when clamped. Max pooling tolerates the duplicates."""
    b=BlockBank(base,tile=4)
    assert torch.equal(b.order,lattice(base.device).flatten())
    return Halo(b.keys,b.far.reshape(36,16,36))


class Runner:
    def __init__(self,e):
        self.e=e
        self.bank={}
        y,x=np.indices((6,6))
        ids=np.argsort(((y-2.5)**2+(x-2.5)**2).ravel(),kind="stable")[:9]
        self.middle=torch.tensor(sorted(ids),device=e.device)

    def prepare(self,arms):
        for p in common.PRODUCTS:
            refs,_=data(p)
            for side in sorted({int(a.split("@")[1]) for a in arms}):
                layers=(16,20) if side==392 else (16,20,23)
                banks=bank_for(self.e,refs,side,layers)
                for k,r in banks.items():
                    self.bank[p,side,k]=BlockBank(r,tile=7) if side==392 else block_bank(r)
                del banks

    def __call__(self,arm,p,image,cuts):
        name,side=arm.split("@")
        side=int(side)
        fields=name.split(".")
        e=self.e
        st=packed.start(e,image,side)
        fixed=fields[0]=="fixed"
        stop=int(fields[1]) if fixed else 16
        packed.advance(e,st,stop,tile=0 if side==392 else None)
        bank=self.bank[p,side,stop]
        z=bank(st.raster()) if side==392 else bank.lookup(st.x)
        extra={}
        if not fixed:
            keep=int(fields[1])
            ids=self.middle if fields[0]=="middle" else ranked(z,keep)
            late=self.bank[p,side,23]
            if fields[0]=="dense":
                packed.advance(e,st,23)
                after=late.lookup(st.x).index_select(0,ids)
                work=36
            else:
                feat=local(e,st,ids,(23,))[23]
                after=late.lookup(feat,ids)
                work=keep
            z=mixed(z,after,cuts[p]["16"],cuts[p]["23"],ids)
            extra.update(selected=keep,retained=work,additional_blocks=7)
        count=2 if side==392 else 6
        score=float(z.flatten().topk(count).values.double().mean())
        patches=(side//14)**2
        cost=stop*patches if fixed else stop*patches+7*work*64
        return dict(score=score,n=(side//28)**2,k=0,side=side,ratio=0,vision_depth=stop if fixed else 23,
                    patch_blocks=cost,top=count,references=8,lookups=1 if fixed else 2,lm_depth=0,**extra)


@torch.inference_mode()
def dispatch(cfg,factory=Runner,arms=ARMS):
    from torch.profiler import profile,ProfilerActivity
    runner=factory(Engine())
    runner.prepare(arms)
    p=common.PRODUCTS[0]
    rgb=load_rgb(data(p)[0][0])
    result={}
    for a in arms:
        runner(a,p,rgb,cfg)
        with profile(activities=[ProfilerActivity.CPU],record_shapes=True) as prof:
            r=runner(a,p,rgb,cfg)
            torch.cuda.synchronize()
        counts=Counter(x.name+str(x.input_shapes[:4]) for x in prof.events()
                       if x.name in ("aten::_efficient_attention_forward","aten::bmm","aten::_local_scalar_dense"))
        assert any("attention_forward" in k for k in counts)
        result[a]=dict(ops=dict(counts),sample=r)
    common.save("summary.json",dict(dispatch=result))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--offset",type=int,default=0)
    args=ap.parse_args()
    score=parents()[0]
    sim=read(score)["sim"]
    cfg={p:read(sim)["scales"][p] for p in common.PRODUCTS}
    if args.profile:
        return dispatch(cfg)
    expected={}
    for p in common.PRODUCTS:
        maps=read(score,p+".json")
        base=read(sim,p+".json")
        assert maps["ids"]==base["ids"]
        for a in ARMS:
            key,side=a.split("@")
            vals=base["values"][a+".k2"] if side=="392" else maps["values"][key.replace("dense.","heat.")]
            for i,z in zip(maps["ids"],vals,strict=True):
                expected[a,i]=z
    timing.measure(ARMS,4,request_factory=Runner,cuts=cfg,offset=args.offset)
    rec=common.read_jsonl(common.OUT/"latency.jsonl")
    diff=[abs(r["score"]-expected[r["arm"],r["id"]]) for r in rec]
    assert max(diff)<1e-10,max(diff)
    common.save("checked.json",dict(rows=len(rec),same=sum(d==0 for d in diff),max_abs=max(diff)))
    print("paired against physical and H01 scores",len(rec),max(diff))


if __name__=="__main__":
    main()
