"""MU01. Two counterbalanced orders and two real images sharing every textual token."""
import json
import sys
import time

import torch
from PIL import Image

from attentionqa.decode import access
from attentionqa.mass import group_indices
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer,template
from revisitqa.anchor import paired
from scorecard import parents,read

ARMS = ("full","mean2","mean","grid","tiled","single","post")


def variants(v):
    tiles = group_indices(v.device)
    grid = tiles[:,0]
    center = v.float().mean(0,keepdim=True).half()
    m = v[tiles].float().mean(1).half()
    a,p,ix = next(paired(v,v.new_zeros(196)))
    assert a=="mean2" and len(ix)==98
    yield "full",v,torch.arange(196,device=v.device)
    yield a,p,ix
    yield "mean",m,grid
    yield "grid",v[grid],grid
    yield "tiled",center.expand(49,-1).contiguous(),grid
    yield "single",center,grid[24:25]
    yield "post",m,grid


def on_image(e,rd,r,views,check):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    ts = [template(e,p,im,v["prompt"],check) for v in views]
    prefix, = {t["prefix"] for t in ts}
    d = dict(image=r["sha256"],visual=tensor_hash(p["visual"]),repair=repair,
             template=[t["template"] for t in ts],ids=[tensor_hash(t["ids"]) for t in ts],
             positions=[tensor_hash(t["pos"]) for t in ts],arms={})
    for arm,u,ix in variants(p["visual"]):
        if arm=="post":
            with access(e,"post",prefix,len(ix)) as calls:
                items = rd.run(p,ts,u,ix,"post")
            assert len(calls)==max(len(z["tokens"]) for z in items)
        else:
            native = check and arm in ("full","mean","single")
            # A native forward cannot apply the documented scalar overflow repair.
            items = rd.run(p,ts,u,ix,arm,(0,1) if native and not repair else ())
        d["arms"][arm] = dict(content=tensor_hash(u),selected=ix.tolist(),answers=items)
    return d


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    frozen = ids[1 if model=="3B" else 2]
    jobs = restore(frozen,part)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            expired()
            cases = [on_image(e,rd,r,d["views"],not i) for r in rs]
            assert all(cases[0][k]==cases[1][k] for k in ("template","ids","positions"))
            assert cases[0]["visual"]!=cases[1]["visual"]
            print(json.dumps(dict(uid=d["uid"],cases=cases),separators=(",",":"),allow_nan=False),
                  file=f,flush=True)
            if not i%4:
                print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=ids,frozen=frozen,model=model,part=part,n=len(jobs),side=392,
                             tokens=rd.ids,arms=ARMS,checks=rd.checks,cap=8,calls=rd.calls,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
