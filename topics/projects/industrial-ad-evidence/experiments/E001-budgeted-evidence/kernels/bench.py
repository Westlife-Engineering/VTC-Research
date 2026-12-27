"""T03b/c. Per-process quality replay, profiler or timing, never mixed."""
import argparse
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path

import torch
from torch.nn.functional import normalize

import common
from engine import Engine
from kernels import packed
from kernels.scoring import extract,fit,scale
from layout.pilot import map_score,uniform
from roles.data import load_rgb
import timing
from vision import prefix
from vision.grid import neighbors


class Request:
    def __init__(self,engine,mode):
        self.engine=engine
        self.mode=mode
        tile=64 if mode=="segmented" else 0 if mode=="cached" else None
        self.start=prefix.start if mode=="native" else packed.start
        self.advance=prefix.advance if mode=="native" else partial(packed.advance,tile=tile)
        self.full=engine.prepare if mode=="native" else partial(packed.prepare,engine,tile=tile)
        self.bank={}
        self.far={}
        self.uniform={k:uniform(k,engine.device)[0] for k in (72,192)}

    def prepare(self,arms):
        for side in sorted({int(arm.split("@")[1]) for arm in arms}):
            self.far[side]=neighbors(side,self.engine.device)
            for p in common.PRODUCTS:
                refs=common.product_rows(p)["ref"]
                bank={k:[] for k in [16,20,24]}
                merged=[]
                for row in refs:
                    st=self.start(self.engine,load_rgb(row),side)
                    for k in bank:
                        v=self.advance(self.engine,st,k).raster()
                        bank[k].append(prefix.normalized(v))
                        if k==16 and side==672:
                            merged.append(v.float().mean(1))
                if merged:
                    bank["gate"]=normalize(torch.cat(merged),dim=-1)
                self.bank[p,side]=bank

    def __call__(self,arm,product,image,cuts):
        op,side=arm.split("@")
        side=int(side)
        n=(side//28)**2
        e=self.engine
        bank=self.bank[product,side]
        cfg=cuts[f"{product}-{side}"]
        extra={}
        if op in ("full","gate","u72","u192"):
            p=self.full(image,side,taps=(16,) if op=="gate" else ())
            if op=="full":
                read=e.read(p)
            elif op.startswith("u"):
                ix=self.uniform[int(op[1:])]
                read=e.read(p,p["visual"][ix],ix)
            else:
                d=map_score(p["blocks"][16].float().mean(1),bank["gate"],1)
                risk=float(d.topk(2).values.mean())
                high=risk>cfg["gate_cut"]
                ix=self.uniform[192 if high else 72]
                read=e.read(p,p["visual"][ix],ix)
                extra.update(high=high,risk=risk)
            k=read["k"]
            return dict(score=read["score"],side=side,n=n,k=k,ratio=k/n,vision_depth=32,
                        length=read["first_length"],lm_depth=36,references=len(bank[16]) if op=="gate" else 0,**extra)
        st=self.start(e,image,side)
        def step(layer):
            z=self.advance(e,st,layer).raster()
            return prefix.top2(prefix.visual_map(z,bank[layer],self.far[side]))
        if op=="cascade":
            risk=step(16)
            high=risk>cfg["cut"]
            score=scale(step(24),cfg,24) if high else scale(risk,cfg,16)
            extra.update(high=high,risk=risk)
        else:
            score=step(int(op[1:]))
        return dict(score=score,side=side,n=n,k=0,ratio=0,vision_depth=st.layer,lm_depth=0,
                    references=len(bank[16]),lookups=2 if extra.get("high") else 1,**extra)


class Mixed:
    """Choose a verified backend by input shape, independent of every image."""
    def __init__(self,engine):
        self.runners={392:Request(engine,"cached"),672:Request(engine,"packed")}

    def prepare(self,arms):
        for side,runner in self.runners.items():
            runner.prepare([arm for arm in arms if arm.endswith(f"@{side}")])

    def __call__(self,arm,product,image,cuts):
        runner=self.runners[int(arm.split("@")[1])]
        return runner(arm,product,image,cuts)


@torch.inference_mode()
def profile(mode,sides):
    from torch.profiler import profile as trace,ProfilerActivity
    e=Engine()
    im=load_rgb(common.product_rows(common.PRODUCTS[0])["ref"][0])
    runner=Request(e,mode)
    summary={}
    for side in sides:
        common.expired()
        p=runner.full(im,side,taps=(8,16,20,24,32))
        st=runner.start(e,im,side)
        for k in (8,16,20,24,32):
            runner.advance(e,st,k)
            assert torch.equal(st.raster(),p["blocks"][k])
        assert torch.equal(prefix.merger(e,st),p["visual"])
        checks={}
        for name,fn in [("tower",lambda:runner.full(im,side)),
                        ("lm",lambda:e.read(p)),
                        ("prefix20",lambda:runner.advance(e,runner.start(e,im,side),20))]:
            with trace(activities=[ProfilerActivity.CPU],record_shapes=True) as prof:
                out=fn()
                torch.cuda.synchronize()
            stats=Counter()
            for event in prof.events():
                if ("scaled_dot_product" in event.name or "efficient_attention" in event.name
                        or event.name=="aten::_local_scalar_dense"):
                    stats[event.name+str(event.input_shapes[:4])]+=1
            checks[name]=dict(stats)
            assert any("scaled_dot_product_attention" in k for k in stats)
            del out,prof
        summary[side]=dict(kernels=checks,partition=packed.plan(side).lengths,
                           segments=packed.segmented(side,e.device).lengths)
        print(side,summary[side])
    common.save("summary.json",dict(mode=mode,dispatch=summary,exact_incremental=True))


def timed(mode,sides,run,offset=0):
    arms=[f"{op}@{side}" for side in sides for op in ("b16","b20","b24","cascade","full")]
    if 672 in sides:
        arms.append("gate@672")
    factory=partial(Request,mode=mode)
    if mode=="mixed":
        assert sides==[392,672]
        arms.extend(["u72@672","u192@672"])
        factory=Mixed
    truth=common.read_jsonl(common.parent_file(run,"predictions.jsonl"))
    cfg={}
    expected={}
    for side in sides:
        for prod in common.PRODUCTS:
            rows=[r for r in truth if r["product"]==prod and r["side"]==side and r["role"]!="ref"]
            group=common.product_rows(prod)
            common.paired(rows,group["fit"]+group["dev"])
            spec=fit(rows)
            cfg[f"{prod}-{side}"]=spec
            raw,triggers=extract(rows,spec)
            for i,row in enumerate(rows):
                for op,scores in raw.items():
                    expected[(f"{op}@{side}",row["id"])]=(float(scores[i]),bool(triggers[op][i]) if op in triggers else None)
    timing.measure(arms,4,request_factory=factory,cuts=cfg,offset=offset)
    for item in common.read_jsonl(common.OUT/"latency.jsonl"):
        score,trigger=expected[item["arm"],item["id"]]
        assert item["score"]==score and item.get("high")==trigger, (item,score,trigger)
    print(mode,"all host scores and decisions verified")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["native","packed","segmented","cached","mixed"])
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--sides",type=int,nargs="+",required=True)
    ap.add_argument("--source")
    ap.add_argument("--offset",type=int,default=0)
    args=ap.parse_args()
    if args.profile:
        profile(args.mode,args.sides)
    else:
        timed(args.mode,args.sides,args.source,args.offset)
