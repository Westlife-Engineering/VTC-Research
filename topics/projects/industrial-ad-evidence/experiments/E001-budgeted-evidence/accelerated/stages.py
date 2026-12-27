"""T4a. Stage timing with explicit boundary synchronizations, separate from end-to-end evidence."""
import json
import time
from collections import defaultdict
import torch
from common import OUT,expired,save
from contrast.runtime import Paths,spec
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from timing import observe,stat
from accelerated.audit import models,layouts,sources
from vision import prefix


def clock():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def one(image,key,r,layout,mode):
    size,side,depth=spec(key)
    e=r.engines[size]
    times={}
    t=clock()
    def lap(k):
        nonlocal t
        now=clock()
        times[k]=(now-t)*1e-6
        t=now
    if mode=="m05":
        image=layout.resize(image)
        lap("pil")
        batch=e.processor.image_processor(images=[image],return_tensors="pt")
        assert batch["image_grid_thw"].tolist()==[[1,side//14,side//14]]
        lap("preprocess")
        px=batch["pixel_values"].to(e.device,dtype=torch.float16)
        grid=batch["image_grid_thw"].to(e.device)
        lap("send")
        cur=packed.geometry(e,px,grid,side)
    else:
        small=layout.resize(image)
        lap("pil")
        layout.send(small)
        lap("send")
        px=layout.pixels()
        lap("preprocess")
        if mode=="lookup":
            grid=torch.tensor([[1,side//14,side//14]],device=e.device)
            cur=packed.geometry(e,px,grid,side)
        else:
            x=e.vi.patch_embed(px)
            x=x.reshape(-1,4,1280).index_select(0,layout.order).reshape(-1,1280)
            cur=layout.resume(x,0)
    lap("embed_geometry")
    layout.advance(cur,depth)
    lap("blocks")
    v=r.banks[key](cur.raster())
    lap("nearest")
    score=float(v.topk(2 if side==392 else 6).values.double().mean())
    mu,sd=r.norm[key]
    lap("score")
    return (score-mu)/sd,times


@torch.inference_mode()
def main():
    root,ctrl,*prior=parents()
    p="bottle_cap"
    e=models(ctrl)
    fast=layouts(e)
    r=Paths(e,p,sources(root),read(root,p+".json"))
    rows=r.rows[:16]
    images=[load_rgb(row) for row in rows]
    stats=defaultdict(list)
    with observe(),(OUT/"stages.jsonl").open("x") as out:
        for key in ("7B.392.b16","3B.672.b23"):
            slot=(key,None,"fixed")
            for phase in ("warm","forward","reverse"):
                xs=list(range(16))
                modes=["m05","lookup","cached"]
                if phase=="reverse":
                    xs.reverse()
                    modes.reverse()
                if phase=="warm":
                    xs=xs[:10]
                for mode in modes:
                    expired()
                    for i in xs:
                        value,parts=one(images[i],key,r,fast[spec(key)[:2]],mode)
                        error=r.verify(rows[i],slot,value,False)
                        record=dict(key=key,phase=phase,id=rows[i]["id"],mode=mode,ms=parts,error=error)
                        print(json.dumps(record,allow_nan=False),file=out)
                        if phase!="warm":
                            for stage,t in parts.items():
                                stats[key,mode,stage].append(t)
                    out.flush()
                print(key,phase)
    results=[dict(key=k,mode=m,stage=a,**stat(ms)) for (k,m,a),ms in stats.items()]
    save("summary.json",dict(p=p,stages=results,scope="synchronized diagnostics only",n=len(rows)))


if __name__=="__main__":
    main()
