"""MY02. Cross 196 projected rows with native and compact positions on MU01."""
import json
import time

from PIL import Image
import torch

from common import OUT,expired,save
from contrast.language import Sharded
from engine import tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.vqa import Answer,template
from scalespaceqa.grid import position
from scalespaceqa.read import Count,encode
from scorecard import parents,read

A,B="m196.p784","m196.p392"
PLANS={A:784,B:392}
REPLAY={"full":392,"full784":784,"s784.p784":784}


def ratio(v):
    assert v.ndim==2 and len(v)==784
    ix=torch.arange(784,device=v.device).view(14,2,14,2).transpose(1,2).reshape(196,4)
    return v[ix].float().mean(1).to(v.dtype),ix[:,0]


def one(e,rd,ctr,r,views,check):
    im=rgb(r)
    start=len(ctr.events)
    p,ts,m,left,h=encode(e,im,views,784,check)
    pooled,ix=ratio(p["visual"])
    grid=p["grid"].clone()
    grid[:,1:]//=2
    small=dict(n=196,grid=grid)
    if check:
        small,lo,_,_,_=encode(e,im,views,392,check)
        assert torch.equal(small["grid"],grid) and small["n"]==196
    else:
        # Text assembly uses only n and the actual 392 grid, compared to MY01b.
        lo=[template(e,small,im,v["prompt"]) for v in views]
    for a,b in zip(ts,lo,strict=True):
        assert a["template"]==b["template"] and a["text"]==b["text"]
        assert torch.equal(a["before"],b["before"]) and torch.equal(a["after"],b["after"])
    rec=dict(image=r["sha256"],meta=h,events=ctr.events[start:],
             compact=[tensor_hash(t["pos"]) for t in lo],content=tensor_hash(pooled),arms={})
    def run(a,q,txt,v,sel,native=False):
        start=len(ctr.events)
        side=784 if q is p else 392
        raw=rd.run(q,txt,v,sel,"full" if native else a,(0,1) if check else ())
        rec["arms"][a]=dict(answers=raw,selected=sel.tolist(),content=tensor_hash(v),
            coords=[tensor_hash(position(t,sel,side)) for t in txt],events=ctr.events[start:])
    run(A,p,ts,pooled,ix)
    seq=torch.arange(196,device=e.device)
    run(B,small,lo,pooled,seq)
    if check:
        assert h["repair"] is None
        run("full",small,lo,small["visual"],seq,True)
        run("full784",p,ts,p["visual"],torch.arange(784,device=e.device),True)
        run("s784.p784",p,ts,m,left)
    return rec


@torch.inference_mode()
def main():
    ids=parents()
    h=read(ids[2])
    assert h["model"]=="7B" and h["panel"]==ids[1] and h["n"]==129
    jobs=sorted(restore(ids[1],"all"),key=lambda it:not it[0]["pilot"])
    e=Sharded(read(ids[0])["source"])
    rd=Answer(e)
    assert rd.ids==h["tokens"] and len(jobs)==129
    ctr=Count(e)
    start=time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            expired()
            assert d["pilot"]==(i<24)
            x=[one(e,rd,ctr,r,d["views"],i in (0,24)) for r in rs]
            print(json.dumps(dict(uid=d["uid"],cases=x),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2),flush=True)
    ctr.close()
    save("summary.json",dict(inputs=ids,n=len(jobs),model="7B",panel=ids[1],tokens=rd.ids,
        checks=rd.checks,cap=8,calls=rd.calls,plans=PLANS,counts=dict(ctr.values),peak=[
            torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
