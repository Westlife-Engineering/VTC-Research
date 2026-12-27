"""RB01. Two answer orders, each with its own blind text and four-way transfer."""
import json
import os
import sys
import time

model, = sys.argv[1:]
assert model in ("7B","LLaVA7")
os.environ["IED_LATEJOIN_FAMILY"] = model
import latejoin.replay as native
assert native.__name__=="latejoin.replay" and native.LL==(model=="LLaVA7")

import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from identical.freeze import restore
from latejoin.core import join,mask
from latejoin.markers import roles
from latejoin.rebind import native_trig,indexer,move
from multitask.panel import rgb
from scorecard import parents,read
from valuebind.core import MODES,OFFSETS,ROUTES,key,positions,redirect,views


def inputs(e,im,v,old,audit):
    if native.LL:
        pre,w,tail,pos,banks,tokens = native.make(e,None,im,None,old,audit)
        return pre,w,tail,pos,banks["F"],tokens
    p=e.prepare(im,392,taps=(16,))
    native.recover(e,p)
    t=[native.template(e,p,im,u["prompt"],audit) for u in v]
    assert t[0]["template"]==old["template"][0] and native.tensor_hash(p["visual"])==old["visual"]
    pre,={u["prefix"] for u in t}
    w=p["n"]
    assert w==196 and torch.equal(t[0]["ids"][:,:pre+w],t[1]["ids"][:,:pre+w])
    full=native.prefill(e,t[0],*native.representation(p["visual"],"full"))
    assert native.fingerprint(full)==old["origin"]
    tail=torch.cat([u["after"] for u in t],0)
    pos=torch.cat([u["pos"][:,:,pre+w:] for u in t],1)
    return pre,w,tail,pos,full,[u["ids"][0,pre+w:].tolist() for u in t]


def answer(e,rd,im,v,old,audit):
    pre,w,tail,pos,bank,tokens=inputs(e,im,v,old,audit)
    slots=[roles(e.tok if native.LL else e.tokenizer,t,view) for t,view in zip(tokens,v,strict=True)]
    n=tail.shape[1]
    assert all(s["n"]==n and all(x+1==y for x,y in zip(s["lex"],s["ends"])) for s in slots)
    def forward(*args):
        return native.ll_forward(e,*args) if native.LL else native.q_forward(e,rd,*args)
    source=tuple(tuple(t.expand(2,-1,-1,-1) for t in kv) for kv in bank)
    pure=tuple(tuple(t[:,:,:pre] for t in kv) for kv in bank)
    results,states={},{}
    for a,visible in (("full",range(n)),("none",())):
        m=mask(tail,pre,w,pre+w,n,visible).expand(2,-1,-1,-1)
        results[a],states[a]=forward(tail,pos,source,m,True)
    c,s=native_trig(e,native.LL,tail,pos)
    idx={a:indexer(*positions(slots,v,a),c,s,a=="own") for a in MODES}
    dst=idx["own"][2]
    m=mask(tail,pre,0,pre+n-1,1,()).expand(2,-1,-1,-1)
    def decode(state,offset):
        ctx=join(pure,redirect(state,dst,offset),n-1)
        return forward(tail[:,-1:],pos[...,-1:],ctx,m,False)[0]
    blind=tuple(tuple(t[:,:,:-1] for t in kv) for kv in states["none"])
    for offset in OFFSETS:
        results[f"base.{offset}"]=decode(blind,offset)
    for a in MODES:
        for what in ("k","both"):
            mixed=move(states["full"],states["none"],idx[a],what)
            for offset in OFFSETS if what=="k" else (0,):
                results[key(a,what,offset)]=decode(mixed,offset)
    assert set(results)=={"full","none",*(f"base.{s}" for s in OFFSETS),*(key(*z) for z in ROUTES)}
    return slots,results


@torch.inference_mode()
def main():
    frozen,base,assets,px,tests=parents()[:5]
    prev=read(px)
    assert prev["model"]==model and prev["part"]=="pilot" and prev["inputs"][:3]==[frozen,base,assets]
    assert read(tests)["passed"]==2
    jobs=restore(frozen,"pilot")
    meta=read(assets)
    ref=read_jsonl(parent_file(base,"depth.jsonl"))
    assert len(jobs)==len(ref)==24
    if not native.LL:
        e=native.Sharded(meta["source"])
        rd=native.Answer(e)
        assert rd.ids==prev["tokens"]
    else:
        rd=None
    path=OUT/"answers.jsonl"
    start=time.monotonic()
    with path.open("x") as fd:
        for i,((d,rs),archive) in enumerate(zip(jobs,ref,strict=True)):
            expired()
            assert d["uid"]==archive["uid"] and d["pilot"]
            v=views(d["views"][0])
            if native.LL:
                qs=[dict(prompt=native.PROMPT+u["prompt"],answers=list(native.ABC)) for u in v]
                if i==0:
                    e=native.Native(meta,qs)
                else:
                    e.questions(qs)
                assert sha(e.opts[0]["text"].encode())==archive["templates"][0]
                assert all(t==prev["tokens"] for t in e.tokens)
            assert e.mapping==prev["map"]
            cases=[]
            for j,(r,old) in enumerate(zip(rs,archive["cases"],strict=True)):
                assert r["sha256"]==old["image"]==d["digests"][j]
                im=rgb(r).resize((392,392),Image.Resampling.BICUBIC)
                slots,results=answer(e,rd,im,v,old,i<2 and j==0)
                if j==0:
                    stamp=slots
                else:
                    assert stamp==slots
                    for a in ("none",*(f"base.{s}" for s in OFFSETS)):
                        assert results[a]==cases[0]["arms"][a]
                cases.append(dict(image=old["image"],arms=results))
            print(json.dumps(dict(uid=d["uid"],cases=cases,slots=slots,
                prompts=[sha(u["prompt"].encode()) for u in v]),allow_nan=False,separators=(",",":")),file=fd,flush=True)
            print(i+1,d["task"],round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=parents(),model=model,n=len(jobs),part="pilot",tokens=prev["tokens"],
       arms=list(results),digest=sha(path.read_bytes()),map=e.mapping,env=native.ENV if native.LL else "4.51.3",
       peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))


if __name__=="__main__":
    main()
