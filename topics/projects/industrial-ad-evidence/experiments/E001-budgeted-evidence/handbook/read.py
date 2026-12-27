"""OQ01. Fix the pictures, the text budget and word inventory, then change how names bind to entries."""
from collections import Counter
import json
import sys
import time

from PIL import Image
import torch

from attentionqa.mass import representation
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from handbook.panel import CHAPTERS,FORMS,retrieve
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents

ARMS = ("full","mean","small")
KEYS = tuple(t+str(j) for t in FORMS for j in (0,1))
LETTERS = ("A","B")
LIMIT = 8


def process(e,im,side):
    im = im.resize((side,side),Image.Resampling.BICUBIC)
    p = e.prepare(im,side,taps=(16,))
    p["repair"] = recover(e,p)
    assert p["n"]==(side//28)**2
    return im,p


def check_budget(ts,words):
    by = dict(zip(KEYS,ts,strict=True))
    for k in KEYS:
        if k.startswith(("linked","crossed")):
            assert Counter(by[k]["ids"].flatten().tolist())==Counter(by["linked0"]["ids"].flatten().tolist())
        assert by[k]["text"]<=by["label0"]["text"]+147
        if k.endswith("1"):
            assert by[k]["text"]==by[k[:-1]+"0"]["text"]
    return dict(tokens=[t["text"] for t in ts],template=[t["template"] for t in ts])


def run(rd,p,ts,v,ix,name,verify):
    out = {}
    for i,j in ((0,4),(4,10)):
        subset = (0,j-i-1) if verify else ()
        results = rd.run(p,ts[i:j],v,ix,name,subset,LIMIT)
        out.update(dict(zip(KEYS[i:j],results,strict=True)))
    return out


@torch.inference_mode()
def main():
    m,phase,part = sys.argv[1:]
    assert phase in ("pilot","rest") and part in ("all","0","1")
    ids = parents()
    data,_,words = retrieve(ids[0])
    jobs = [g for g in data if g["split"]==phase and
            (part=="all" or list(CHAPTERS).index(g["category"])%2==int(part))]
    e,rd = setup(m,ids,LETTERS)
    ctr,text = {},{}
    start = time.monotonic()
    with (OUT/"out.jsonl").open("x") as f:
        for i,u in enumerate(jobs):
            expired()
            c = u["category"]
            image = rgb(u)
            big,p = process(e,image,392)
            small,s = process(e,image,196)
            q = [words[c][k] for k in KEYS]
            ts = templates(e,p,big,q,True,LETTERS,not i)
            us = templates(e,s,small,q,True,LETTERS,not i)
            meta = check_budget(ts,q)
            assert meta==check_budget(us,q) and meta==text.setdefault(c,meta)
            v,ix = representation(p["visual"],"full")
            w,jx = representation(v,"mean")
            y,kx = s["visual"],torch.arange(49,device=e.device)
            if c not in ctr:
                bs = templates(e,p,big,q,False,LETTERS,not i)
                ctr[c] = dict(answers=run(rd,p,bs,w[:0],jx[:0],"blind",False),**check_budget(bs,q))
            row = dict(ticket=u["ticket"],digest=u["sha256"],category=c,
                grid=[p["grid"].tolist(),s["grid"].tolist()],repairs=[p["repair"],s["repair"]],arms={})
            for a,r,tt,vv,j in (("full",p,ts,v,ix),("mean",p,ts,w,jx),("small",s,us,y,kx)):
                verify = not r["repair"] and ((i==0) or not any(z["name"]==a for z in rd.checks))
                z = run(rd,r,tt,vv,j,a,verify)
                row["arms"][a] = dict(answers=z,content=tensor_hash(vv),slots=len(j),coords=j.tolist())
            print(json.dumps(row,separators=(",",":"),ensure_ascii=False,allow_nan=False),file=f,flush=True)
            if i%4==3:
                print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    assert len(rd.checks)==12 and rd.calls==6*len(jobs)+2*len(ctr)
    save("blind.json",ctr)
    save("summary.json",dict(inputs=ids,model=m,phase=phase,part=part,n=len(jobs),groups=len(ctr),keys=KEYS,
         checks=rd.checks,calls=rd.calls,tokens=rd.ids,layouts=text,cap=LIMIT,arms=ARMS,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
