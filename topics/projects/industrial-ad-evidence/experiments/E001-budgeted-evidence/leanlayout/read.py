"""OV01. Read both ends of a CLIP-selected range without exposing the target direction."""
import json
import sys
import time

# LLaVA's own dependencies must be loaded before any other model code.
if sys.argv[1]=="llava":
    from semanticbudget.language import Native,ENV,visual,decode,qs,audit,digest
else:
    from engine import tensor_hash as digest
    from fruitqa.read import setup,templates
    from handbook.read import process,LETTERS
    from multitask.panel import rgb
    from semantictransfer.design import anchors

import torch

from common import OUT,expired,save
from handbook.panel import CHAPTERS
from leanlayout.rules import MODES,KEYS,LIMIT,panel
from leanlayout.factor import generate,MODES as CONTROLS
from scorecard import parents,read
from semanticbudget.joint import pool
from semanticbudget.layout import MASKS


def llava(e,r,d,book,options,layouts,verify,checks,factor=False):
    c = r["category"]
    e.questions(qs(book,c))
    pix,x,v = visual(e,r,d)
    assert options.setdefault(c,dict(tokens=e.tokens,words=e.text,settings=e.opts))["settings"]==e.opts
    out = {}
    for num,(j,u,_) in enumerate(generate(v,layouts,factor)):
        expired()
        z = {}
        for k,(before,after) in enumerate(e.ref):
            y = torch.cat((before,u,after))[None]
            ans,first = decode(e,y,k)
            if verify and k in (0,3) and num in ((1,2) if factor else (0,1)):
                checks.append(dict(index=j,key=KEYS[k],**audit(e,pix,y,k,first,ans,False)))
            z[KEYS[k]] = ans
        out[j] = dict(visual=digest(u),responses=z,slots=len(u))
    return digest(x),digest(pix),False,out


def qwen(e,rd,r,book,options,layouts,verify,checks,factor=False):
    im,p = process(e,rgb(r),672)
    c = r["category"]
    ts = templates(e,p,im,[book[c][k] for k in KEYS],True,LETTERS,c not in options)
    meta = dict(tokens=rd.ids,words=[u["text"] for u in ts],settings=[u["template"] for u in ts])
    assert options.setdefault(c,meta)==meta
    out = {}
    for num,(j,u,ix) in enumerate(generate(p["visual"],layouts,factor)):
        if not factor:
            assert ix.tolist()==list(anchors(layouts[j]))
        ck = (0,3) if verify and num in ((1,2) if factor else (0,1)) else ()
        z = rd.run(p,ts,u,ix,"layout_"+str(j),ck,cap=LIMIT)
        out[j] = dict(visual=digest(u),responses=dict(zip(KEYS,z,strict=True)),slots=len(u))
    return digest(p["visual"]),digest(p["pixels"]),p["repair"],out


@torch.inference_mode()
def main():
    family,phase,part,*extras = sys.argv[1:]
    assert extras in ([],["factor"],["conflict"])
    factor = extras==["factor"]
    conflict = extras==["conflict"]
    assert family in ("llava","7B","3B") and phase in ("pilot","rest") and part in ("0","1","all")
    ids = parents()
    if conflict:
        from leanlayout.conflict import locked
        q,_,book,plan,details = locked(ids[0],ids[2],ids[3])
    else:
        q,_,book,plan,details = panel(ids[0],ids[2])
    work = [(r,b,d) for r,b,d in zip(q,plan,details,strict=True) if r["split"]==phase
           and (part=="all" or list(CHAPTERS).index(r["category"])%2==int(part))]
    if family=="llava":
        e = Native(read(ids[1]),qs(book,work[0][0]["category"]))
        rd = None
    else:
        e,rd = setup(family,ids,LETTERS)
    options,checks = {},[]
    tic = time.monotonic()
    total = 0
    with (OUT/"out.jsonl").open("x") as stream:
        for i,(r,b,d) in enumerate(work):
            expired()
            # Ordering is by integer partition index, never by final preference or position of the correct answer.
            if conflict:
                indexes = sorted({j for ctrl in b["modes"].values() if ctrl for j in ctrl["pair"]})
            else:
                indexes = sorted({j for m in (CONTROLS if factor else MODES) for j in b["layouts"][m]})
            layouts = {j:MASKS[j] for j in indexes}
            verify = r["category"] not in options
            if rd is None:
                origin,pix,repair,out = llava(e,r,d,book,options,layouts,verify,checks,factor)
            else:
                origin,pix,repair,out = qwen(e,rd,r,book,options,layouts,verify,checks,factor)
            total += len(out)
            z = dict(ticket=r["ticket"],file=r["sha256"],category=r["category"],origin=origin,
                     pixels=pix,repair=repair,measures=out)
            print(json.dumps(z,allow_nan=False,separators=(",",":")),file=stream,flush=True)
            if i%4==3:
                print(i+1,len(work),total,round(time.monotonic()-tic,2),flush=True)
    ck = checks if rd is None else rd.checks
    assert len(ck)==4*len(options)
    save("summary.json",dict(inputs=ids,family=family,phase=phase,part=part,options=options,factor=factor,conflict=conflict,
         n=len(work),calls=total,checks=ck,keys=KEYS,cap=LIMIT,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
