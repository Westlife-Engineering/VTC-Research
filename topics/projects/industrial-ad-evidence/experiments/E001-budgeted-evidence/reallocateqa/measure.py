"""ND01. Content versus repetition in a shared variable density schedule."""
from contextlib import contextmanager
from itertools import product
import json
import sys
import time

from PIL import Image
import torch

from attentionqa.mass import bias,representation
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from multitask.release import BOX,load
from multitask.vqa import Answer,template
from reallocateqa.plan import SEED,pieces,plan
from scorecard import parents,read

REGIONS = ("hot","cold")
TYPE = ("detail","repeat")
MASS = ("raw","area")
ARMS = ("full","mean",*(".".join(t) for t in product(REGIONS,TYPE,MASS)))


def pooling(v,spans):
    data = []
    for branch in (0,1):
        sizes = [len(t[branch]) for t in spans]
        # Explicit groups of equal cardinality to avoid padding and changes in reduction order.
        part = v.new_empty((len(spans),v.shape[1]))
        for n in set(sizes):
            out = [i for i,k in enumerate(sizes) if k==n]
            s = torch.tensor([spans[i][branch] for i in out],device=v.device)
            part[out] = v[s].float().mean(1).half()
        data.append(part)
    anchors = torch.tensor([s[0] for s,b in spans],device=v.device)
    area = torch.tensor([len(s) for s,b in spans],device=v.device)
    assert torch.equal(data[0][area!=1],data[1][area!=1])
    assert torch.equal(data[0][area==1],v[anchors[area==1]])
    return data,anchors,area


def corrected(pad,pre,area,q):
    k = len(area)
    mask = bias("mean",pre,k,pad,torch.half)
    # Only post-image queries receive the score offset, never the visual block.
    delta = (area.float()/4).log().half()
    mask[:,:,pre+k:,pre:pre+k] = delta
    return mask[:,:,-q:,:]


@contextmanager
def access(e,pre,area):
    count = []
    def inject(mod,args,kw):
        pad = kw["attention_mask"]
        assert pad.ndim==2 and pad[:,pre:pre+len(area)].all()
        q = pad.shape[-1] if not count else 1
        if count:
            assert count[-1]+1==pad.shape[-1] and kw["input_ids"].shape[1]==1
        count.append(pad.shape[-1])
        kw["attention_mask"] = corrected(pad,pre,area,q)
        return args,kw
    handle = e.lm.register_forward_pre_hook(inject,with_kwargs=True)
    try:
        yield count
    finally:
        handle.remove()


def one(e,rd,r,views,z,check):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    ts = [template(e,p,im,t["prompt"],check) for t in views]
    pre, = {t["prefix"] for t in ts}
    v = p["visual"]
    row = dict(image=r["sha256"],visual=tensor_hash(v),repair=repair,
               template=[t["template"] for t in ts],arms={})
    for name in ("full","mean"):
        y,ix = representation(v,name)
        verify = (0,1) if check and not repair else ()
        answers = rd.run(p,ts,y,ix,name,verify)
        row["arms"][name] = dict(content=tensor_hash(y),selected=ix.tolist(),answers=answers)
    if check:
        with access(e,pre,torch.full((49,),4,device=e.device)) as calls:
            baseline = rd.run(p,ts,y,ix,"identity")
        assert baseline==answers
    for region in REGIONS:
        versions,ix,area = pooling(v,pieces(z,region))
        for content,y in zip(TYPE,versions,strict=True):
            for mass in MASS:
                name = ".".join((region,content,mass))
                if mass=="raw":
                    answers = rd.run(p,ts,y,ix,name,(0,) if check else ())
                else:
                    with access(e,pre,area) as calls:
                        answers = rd.run(p,ts,y,ix,name)
                    assert len(calls)==max(len(t["tokens"]) for t in answers)
                row["arms"][name] = dict(content=tensor_hash(y),selected=ix.tolist(),
                                        area=area.tolist(),answers=answers)
    assert tuple(row["arms"])==ARMS
    return row


@torch.inference_mode()
def main():
    model,part,task = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    frozen = ids[1 if model=="3B" else 2]
    jobs = [(d,rows) for d,rows in restore(frozen,part)
            if d["task"] in task.split(",") and all(r["status"]=="abnormal" for r in rows)]
    assert jobs
    boxes = load("mmad_bbox.json",BOX)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"density.jsonl").open("x") as f:
        for i,(d,rows) in enumerate(jobs):
            expired()
            b = [boxes[r["id"]] for r in rows]
            z = plan(b,d["uid"])
            assert z["hot"]==plan(b[::-1],d["uid"])["hot"]
            cases = [one(e,rd,r,d["views"],z,not i) for r in rows]
            print(json.dumps(dict(uid=d["uid"],design=z,cases=cases),allow_nan=False,
                             separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model=model,frozen=frozen,n=len(jobs),part=part,task=task,
                             tokens=rd.ids,cap=8,arms=ARMS,checks=rd.checks,calls=rd.calls,seed=SEED,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
