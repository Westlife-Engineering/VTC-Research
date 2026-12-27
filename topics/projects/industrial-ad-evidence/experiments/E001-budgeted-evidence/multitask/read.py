"""MF01. Compare shared selections on identical prompts. Labels and boxes are used only in scoring."""
import json
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image

from common import OUT, expired, save
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.vqa import template, Answer
from scorecard import parents,read

SIDE = 392


def distance(q,r):
    assert q.shape==r.shape==(196,4,1280)
    a,b = [F.normalize(t.float().flatten(0,1),dim=-1) for t in (q,r)]
    g = torch.arange(196,device=a.device)
    pos = torch.stack([g//14,g%14],-1)
    local = (pos[:,None]-pos[None,:]).abs().amax(-1)<=1
    sim = (a @ b.T).view(196,4,196,4).masked_fill(~local[:,None,:,None],-torch.inf)
    result = (1-sim.amax((2,3))).amax(-1)
    assert torch.isfinite(result).all()
    return result


def selectors(score):
    ids = torch.arange(196,device=score.device)
    tiles = ids.reshape(7,2,7,2).transpose(1,2).reshape(49,4)
    grid = tiles[:,0]
    pick = tiles.gather(1,score[tiles].argmax(1)[:,None])[:,0].sort().values
    glob = torch.argsort(score,descending=True,stable=True)[:49].sort().values
    return ids,tiles,grid,pick,glob


def variants(v,ref,score):
    ids,tiles,grid,pick,glob = selectors(score)
    yield "full",v,ids
    yield "reference",ref,ids
    yield "grid",v[grid],grid
    yield "mean",v[tiles].float().mean(1).half(),grid
    yield "local",v[pick],pick
    yield "global",v[glob],glob
    yield "layout",ref[glob],glob


def prepare(e,row):
    im,normal = [rgb(row,s).resize((SIDE,SIDE),Image.Resampling.BICUBIC) for s in (False,True)]
    p,n = [e.prepare(x,SIDE,taps=(16,)) for x in (im,normal)]
    for t in (p,n):
        t["repair"] = recover(e,t)
    val = distance(p["blocks"][16],n["blocks"][16])
    return im,p,n,val


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    ref = parents()[0]
    group = panel(ref,part,src)
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    reader = Answer(e)
    begin = time.monotonic()
    questions = 0
    precision = []
    with (OUT/"answers.jsonl").open("x") as f:
        for j,row in enumerate(group):
            expired()
            im,p,n,val = prepare(e,row)
            for origin,item in (("query",p),("normal",n)):
                if item["repair"]:
                    precision.append(dict(index=j,origin=origin,**item["repair"]))
                    print("precision",precision[-1])
            # Questions are independent. Nothing from an earlier answer is placed in the next prompt.
            ts = [template(e,p,im,q["prompt"],j==0) for q in row["questions"]]
            data = dict(id=row["id"],image=row["sha256"],normal=row["reference_sha256"],
                        visual=tensor_hash(p["visual"]),refvis=tensor_hash(n["visual"]),
                        values=val.tolist(),text=[t["text"] for t in ts],template=[t["template"] for t in ts],
                        questions=[q["id"] for q in row["questions"]],arms={})
            for name,v,ix in variants(p["visual"],n["visual"],val):
                assert len(torch.unique(ix))==len(ix) and (ix[1:]>ix[:-1]).all()
                check = (0,len(ts)-1) if not j and name in ("full","global","mean") else ()
                out = reader.run(p,ts,v,ix,name,check)
                data["arms"][name] = dict(selected=ix.tolist(),content=tensor_hash(v),answers=out)
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
            questions += len(ts)
            print(model,row["source"],j+1,len(group),questions,round(time.monotonic()-begin,2))
    save("summary.json",dict(input=parents(),panel=ref,model=model,part=part,sources=src,lock=e.lock,
                             n=len(group),questions=questions,arms=list(data["arms"]),checks=reader.checks,
                             tokens=reader.ids,calls=reader.calls,side=SIDE,cap=8,reference_in_prompt=False,
                             precision=precision,
                             peak=[int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
