"""OM01. No marking on the object. Both numerical descriptions specify the same image line."""
import json
import sys
import time

import torch

from amend.panel import SETS,queries
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup
from gauge.inner import ALL
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents,read
from unprompted.fresh import follow

ARMS = ("full","mean")
EDGES = {"x":("horizontal","vertical","width","left","right"),
         "y":("vertical","horizontal","height","top","bottom")}
LIMIT = 30


def questions(c):
    axis,obj,_,_ = SETS[c]
    side,line,measure,a,b = EDGES[axis]
    prefix = f"This {obj} has one annotated defect. "
    out = {}
    for j,(start,end) in enumerate(((a,b),(b,a))):
        for k in ALL:
            dist = k if not j else 100-k
            out[f"line{j}.{k}"] = (prefix+f"Imagine a {line} line at {dist}% of the image {measure}, "
                   f"measured from the {start} edge. Give the {side} position of the defect relative to "
                   "this line in one short phrase.")
        out[f"number{j}"] = (prefix+f"The {side} coordinate goes from 0 at the {start} edge of the image "
                  f"to 100 at the {end} edge. Give the {side} coordinate of the center of the defect. "
                  "Reply with one integer only.")
    out["middle"] = follow(c)["relative"]
    assert len(set(out.values()))==13
    return out


def ask(e,rd,p,ts,v,ix,name,check):
    keys = list(ts)
    result = {}
    for start,end in ((0,6),(6,13)):
        items = keys[start:end]
        verify = (0,4,5) if check else ()
        a = rd.run(p,[ts[k] for k in items],v,ix,name,verify,LIMIT)
        for k,z in zip(items,a,strict=True):
            result[k] = dict(raw=z["raw"],stop=z["stop"],tokens=z["tokens"])
    return result


@torch.inference_mode()
def main():
    m,part = sys.argv[1:]
    ids = parents()
    e,rd = setup(m,ids,("A","B"))
    src = ids[2 if m=="7B" else 1]
    prior = read(src)
    assert prior["inputs"][0]==ids[0] and prior["model"]==m and prior["fold"]==part
    old = read_jsonl(parent_file(src,"edits.jsonl"))
    jobs = [u for u in queries(ids[0]) if list(SETS).index(u["category"])%2==int(part)]
    assert len(jobs)==len(old)==36
    begin = time.monotonic()
    ctrl = {}
    with (OUT/"guide.jsonl").open("x") as f:
        for i,(r,x) in enumerate(zip(jobs,old,strict=True)):
            expired()
            c = r["category"]
            assert r["ticket"]==x["ticket"] and r["sha256"]==x["image"]
            im = rgb(r)
            q = questions(c)
            p = e.prepare(im,392,taps=(16,))
            fix = recover(e,p)
            ts = {k:make(e,p,t,True,im if c not in ctrl else None) for k,t in q.items()}
            rec = dict(ticket=r["ticket"],digest=r["sha256"],repair=fix,arms={},
                       templates={k:t["template"] for k,t in ts.items()})
            for arm in ARMS:
                v,ix = representation(p["visual"],arm)
                assert tensor_hash(v)==x["arms"][arm]["content"] and ix.tolist()==x["arms"][arm]["ids"]
                name = "recovered" if fix and arm=="full" else arm
                rec["arms"][arm] = ask(e,rd,p,ts,v,ix,name,not i)
            print(json.dumps(rec,ensure_ascii=False,separators=(",",":")),file=f,flush=True)
            if c not in ctrl:
                tt = {k:make(e,p,t,False) for k,t in q.items()}
                ctrl[c] = ask(e,rd,p,tt,v[:0],ix[:0],"blind",False)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==150 and len(ctrl)==3
    save("blind.json",ctrl)
    save("summary.json",dict(inputs=ids,base=src,model=m,n=len(jobs),part=part,questions={c:questions(c) for c in ctrl},
        arms=ARMS,checks=rd.checks,cap=LIMIT,calls=rd.calls,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
