"""MY01. Use every projected content grid with each real text and vision span."""
from collections import Counter
import json
import sys
import time

from PIL import Image
import torch

from common import OUT,expired,save
from contrast.language import Sharded
from engine import tensor_hash
from identical.freeze import restore
from identical.read import variants
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer,template
from scalespaceqa.grid import blocks,pool,position,PLANS,SIDES,WIDE
from scorecard import parents,read


class Count:
    """Count tower invocations and distinguish prefill and cached generation."""
    def __init__(self,e):
        self.values=Counter()
        self.events=[]
        def vision(module,args,kw):
            pixels=args[0] if args else kw["hidden_states"]
            self.events.append(("vision",len(pixels)))
            self.values[f"vision.{len(pixels)}"]+=1
        def language(module,args,kw):
            embeds=kw.get("inputs_embeds")
            if embeds is None:
                embeds=kw["input_ids"]
            b,n=embeds.shape[:2]
            self.events.append(("language",b,n))
            self.values[f"language.b{b}."+("prefill" if n>1 else "decode")]+=1
        self.handles=[e.vi.register_forward_pre_hook(vision,with_kwargs=True),
                      e.lm.register_forward_pre_hook(language,with_kwargs=True)]

    def close(self):
        for hook in self.handles:
            hook.remove()


def encode(e,im,views,side,check):
    im=im.resize((side,side),Image.Resampling.BICUBIC)
    p=e.prepare(im,side,taps=(16,))
    fix=recover(e,p)
    ts=[template(e,p,im,v["prompt"],check) for v in views]
    anchors=blocks(side,e.device)[:,0]
    v=p["visual"]
    m=pool(v,side)
    if side==392:
        _,old,coords=next((k,w,ix) for k,w,ix in variants(v) if k=="mean")
        assert torch.equal(old,m) and torch.equal(coords,anchors)
    meta=dict(side=side,repair=fix,visual=tensor_hash(v),pooled=tensor_hash(m),
              pixels=tensor_hash(p["pixels"]),template=[t["template"] for t in ts],
              ids=[tensor_hash(t["ids"]) for t in ts],positions=[tensor_hash(t["pos"]) for t in ts],
              text=[t["text"] for t in ts],prefix=[t["prefix"] for t in ts],
              kept_pos=[tensor_hash(position(t,anchors,side)) for t in ts])
    return p,ts,m,anchors,meta


def one(e,rd,ctr,r,views,check,plans):
    im=rgb(r)
    grids={}
    meta={}
    for side in SIDES:
        expired()
        before=len(ctr.events)
        p,ts,m,ix,rec=encode(e,im,views,side,check)
        meta[side]=dict(**rec,events=ctr.events[before:])
        grids[side]=(p,ts,m,ix)
        if side!=196:
            for lo,hi in zip(grids[196][1],ts,strict=True):
                assert lo["template"]==hi["template"] and lo["text"]==hi["text"]
                assert torch.equal(lo["before"],hi["before"]) and torch.equal(lo["after"],hi["after"])
    arms={}
    for a,(s,c) in plans.items():
        expired()
        p,ts,_,ix=grids[c]
        u=grids[s][2]
        if a in ("full","full784"):
            u=p["visual"]
            ix=torch.arange(len(u),device=e.device)
        native=a in ("full","full784","s196.p196")
        validate=check and not meta[s]["repair"] and (native or a in ("s392.p392","s784.p196","s784.p784"))
        before=len(ctr.events)
        items=rd.run(p,ts,u,ix,"full" if native else a,(0,1) if validate else ())
        events=ctr.events[before:]
        batch=[v for v in events if v[0]=="language" and v[1]==2]
        assert len(batch)==max(len(t["tokens"]) for t in items)
        assert batch[0][-1]==len(ix)+max(t["text"] for t in ts)
        assert all(v[2]==1 for v in batch[1:])
        arms[a]=dict(content=tensor_hash(u),selected=ix.tolist(),answers=items,
                     coords=[tensor_hash(position(t,ix,c)) for t in ts],events=events)
    return dict(image=r["sha256"],meta=meta,arms=arms)


@torch.inference_mode()
def main():
    ids=parents()
    old=read(ids[2])
    assert old["model"]=="7B" and old["frozen"]==ids[1] and old["part"]=="pilot"
    assert sys.argv[1:] in ([],["wide"])
    wide=bool(sys.argv[1:])
    plans=WIDE if wide else PLANS
    part="all" if wide else "pilot"
    jobs=restore(ids[1],part)
    assert len(jobs)==(129 if wide else 24)
    if wide:
        assert read(ids[3])["frozen"]==ids[1] and read(ids[3])["part"]=="rest"
        # Run repeated pilot first, keeping both groups in the same process.
        jobs=sorted(jobs,key=lambda it:not it[0]["pilot"])
    e=Sharded(read(ids[0])["source"])
    rd=Answer(e)
    assert rd.ids==old["tokens"]
    ctr=Count(e)
    start=time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            cases=[one(e,rd,ctr,r,d["views"],i==0,plans) for r in rs]
            for s in SIDES:
                a,b=[u["meta"][s] for u in cases]
                assert all(a[k]==b[k] for k in ("template","ids","positions","kept_pos"))
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),
                  file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2),flush=True)
    ctr.close()
    save("summary.json",dict(model="7B",inputs=ids,panel=ids[1],part=part,n=len(jobs),
         tokens=rd.ids,checks=rd.checks,cap=8,calls=rd.calls,sides=SIDES,plans=plans,
         counts=dict(ctr.values),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
