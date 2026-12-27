"""OF01. All report variants are asked regardless of the true image state."""
import json
import sys
import time

import torch

from amend.design import LETTERS,questions,external
from amend.panel import SETS,queries
from attentionqa.mass import representation
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from multitask.read import prepare
from reallocateqa.multiread import locations,pieces,pooling
from scorecard import parents

METHODS = ("full","mean","detail","peak")
SIZE = dict(full=196,mean=49,detail=49,peak=16)
CAP = 8


def variants(v,z):
    for arm in METHODS[:2]:
        yield arm,*representation(v,arm)
    g = locations(z.tolist())["own"]
    (a,b),ix,_ = pooling(v,pieces(g,"hot"))
    yield "detail",a,ix
    top = torch.argsort(z,descending=True,stable=True)[:16].sort().values
    yield "peak",v[top],top


def call(e,rd,p,ts,v,ix,name,check):
    keys = list(ts)
    out = {}
    for a,b in ((0,6),(6,10),(10,14)):
        qc = (0,b-a-1) if check and len(ix) else ()
        answers = rd.run(p,[ts[k] for k in keys[a:b]],v,ix,name,qc,CAP)
        out.update(dict(zip(keys[a:b],answers,strict=True)))
    return out


@torch.inference_mode()
def main():
    model,fold = sys.argv[1:]
    ids = parents()
    items = [r for r in queries(ids[0]) if list(SETS).index(r["category"])%2==int(fold)]
    assert len(items)==36
    e,rd = setup(model,ids,tuple(LETTERS))
    begin = time.monotonic()
    control = {}
    with (OUT/"edits.jsonl").open("x") as file:
        for i,r in enumerate(items):
            expired()
            im,p,n,z = prepare(e,r)
            c = r["category"]
            q = questions(c)
            ts = dict(zip(q,templates(e,p,im,q.values(),True,LETTERS,c not in control),strict=True))
            out = dict(ticket=r["ticket"],image=r["sha256"],reference=r["reference_sha256"],
                       template={k:t["template"] for k,t in ts.items()},repair=p["repair"],ref_repair=n["repair"],
                       values=z.tolist(),arms={})
            for arm,v,ix in variants(p["visual"],z):
                name = "recovered" if arm=="full" and p["repair"] else arm
                ans = call(e,rd,p,ts,v,ix,name,not i)
                assert len(ix)==SIZE[arm] and len(ans)==14
                out["arms"][arm] = dict(content=tensor_hash(v),ids=ix.tolist(),answers=ans)
            print(json.dumps(out,allow_nan=False,separators=(",",":")),file=file,flush=True)
            if c not in control:
                control[c] = {}
                for j in range(-1,4):
                    header = "" if j<0 else external(c,j)
                    xs = [header+a for a in q.values()]
                    tt = dict(zip(q,templates(e,p,None,xs,False,LETTERS,not i),strict=True))
                    control[c][str(j)] = call(e,rd,p,tt,v[:0],ix[:0],"text",False)
            print(i+1,len(items),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==3*(4*len(items)+5*len(control))
    save("controls.json",control)
    save("summary.json",dict(inputs=ids,model=model,n=len(items),fold=fold,categories=list(control),
        sizes=SIZE,cap=CAP,words=LETTERS,tokens=rd.ids,checks=rd.checks,calls=rd.calls,
        questions={c:questions(c) for c in control},peak=[torch.cuda.max_memory_allocated(i)
        for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
