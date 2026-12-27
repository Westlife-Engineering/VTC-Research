"""OU02a. Probe numerical order dependence in the image encoder before attributing effects to context."""
from collections import defaultdict
import json
import sys

import numpy as np
import torch

from attentionqa.mass import representation
from batchrule.design import COLORS,CAP
from batchrule.freeze import retrieve
from common import expired,OUT,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from scorecard import dump_metrics,metric,parents,table
from temporalqa.freeze import image

PAIRS = ("FT","EE","FE","ET")
WORDS = ("Yes","No")
TASK = ("Is there any sticker at the upper site near the middle of the bottle? Answer Yes or No only.",
        "Is there any sticker at the lower site near the base of the bottle? Answer Yes or No only.")


def change(x,y):
    z = (x.float()-y.float()).abs()
    return dict(equal=int(torch.equal(x,y)),changed=float((z>0).float().mean()),max=float(z.max()),
        relative=float(z.norm()/x.float().norm()))


def stack(e,ps,traces=None):
    handles = []
    if traces is not None:
        def tap(name):
            def log(module,args,out):
                y = out.view(len(ps),-1)
                for j in range(1,len(ps)):
                    traces[name,j].append(change(y[0],y[j]))
            return log
        items = {"embed":e.vi.patch_embed,"attn_0":e.vi.blocks[0].attn,"qkv_0":e.vi.blocks[0].attn.qkv,
                 "merge":e.vi.merger,**{"block_"+str(i):e.vi.blocks[i] for i in (0,3,7,15,23,31)}}
        handles = [layer.register_forward_hook(tap(name)) for name,layer in items.items()]
    try:
        v = e.vi(torch.cat([p["pixels"] for p in ps]),grid_thw=torch.cat([p["grid"] for p in ps]))
        assert v.isfinite().all()
        return v.reshape(len(ps),196,e.width)
    finally:
        for h in handles:
            h.remove()


def readout(rd,p,ts,v,name,check):
    u,j = representation(v,name)
    arm = name if check else "packed"
    return rd.run(p,ts,u,j,arm,(0,1) if check else (),cap=CAP)


def digest_answer(a,b):
    shifts = []
    for x,y in zip(a,b,strict=True):
        z = np.array(x["scores"])-np.array(y["scores"])
        shifts.append(abs(z[0]-z[1]))
    return dict(shift=np.mean(shifts),worst=max(shifts),different=sum(x["tokens"]!=y["tokens"] for x,y in zip(a,b)))


def collapse(meta,g):
    return dict(**meta,n=len(g),equal=sum(v["equal"] for v in g),changed=np.mean([v["changed"] for v in g]),
         relative=np.mean([v["relative"] for v in g]),largest=max(v["max"] for v in g))


@torch.inference_mode()
def main():
    ids = parents()
    model, = sys.argv[1:]
    _,_,demos = retrieve(ids[0])
    e,rd = setup(model,ids,WORDS)
    traces = defaultdict(list)
    effect = defaultdict(list)
    neighbors = defaultdict(list)
    with (OUT/"position.jsonl").open("x") as stream:
        for c in COLORS:
            expired()
            ims = [image(demos[c][t]) for t in PAIRS]
            ps = [e.prepare(im,392) for im in ims]
            # Every image is the only item changed at its offset in four distinct rotations.
            maps = [[None]*4 for _ in range(4)]
            for i in range(4):
                v = stack(e,ps[i:]+ps[:i])
                for j in range(4):
                    maps[(i+j)%4][j] = v[j].clone()
            for i,p in enumerate(ps):
                expired()
                repeated = stack(e,[p]*4,traces)
                ref = p["visual"]
                for j in range(4):
                    neighbors[j].append(change(repeated[j],maps[i][j]))
                candidates = [("one",0,ref),("two",0,stack(e,[p]*2)[0]),("three",0,stack(e,[p]*3)[0])]
                candidates.extend(("four",j,u) for j,u in enumerate(maps[i]))
                ts = templates(e,p,ims[i],TASK,True,WORDS,i==0)
                rec = {}
                for layout in ("full","mean"):
                    original = None
                    for n,j,u in candidates:
                        key = f"{n}.{j}.{layout}"
                        ans = readout(rd,p,ts,u,layout,n=="one" and i==0 and c==COLORS[0])
                        if n=="one":
                            original = ans
                        delta = digest_answer(original,ans)
                        t = change(representation(ref,layout)[0],representation(u,layout)[0])
                        effect[n,j,layout].append(dict(**t,**delta))
                        rec[key] = dict(hash=tensor_hash(u),answers=ans,**t,**delta)
                print(json.dumps(dict(ticket=demos[c][PAIRS[i]]["ticket"],conditions=rec),
                      allow_nan=False,separators=(",",":")),file=stream,flush=True)
            print(c,rd.calls,flush=True)
    table("blocks.csv",[collapse(dict(tap=k,position=j),v) for (k,j),v in traces.items()])
    table("neighbors.csv",[collapse(dict(position=j),g) for j,g in neighbors.items()])
    out = []
    for (n,j,l),g in effect.items():
        out.append(dict(**collapse(dict(count=n,position=j,layout=l),g),questions=2*len(g),
             flips=sum(r["different"] for r in g),mean_gap_change=np.mean([r["shift"] for r in g]),
             max_gap_change=max(r["worst"] for r in g)))
    table("positions.csv",out)
    dump_metrics([metric("visual stack identity","mmad",v["count"]+"."+str(v["position"])+"."+v["layout"],
                "equal single",v["equal"],"count","positions.csv") for v in out])
    save("summary.json",dict(inputs=ids,model=model,n=12,checks=rd.checks,calls=rd.calls,
         sdpa=type(e.vi.blocks[0].attn).__name__,dtype=str(e.vi.patch_embed.proj.weight.dtype)))


if __name__=="__main__":
    main()
