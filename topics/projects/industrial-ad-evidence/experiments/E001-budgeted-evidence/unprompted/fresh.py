"""OJ03. Revisit location omission with natural prompts on the other 48 OF products."""
import json
import sys
import time

import torch

from amend.panel import SETS,queries
from amend.read import variants
from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.read import setup
from multitask.panel import rgb
from multitask.precision import recover
from multitask.read import prepare
from scorecard import parents,read
from unprompted.lock import ARMS,LIMIT,jobs
from unprompted.rubric import questions

FRESH = (*ARMS,"small")
KEYS = ("short","KW","WK","sentence","shape","relative")


def follow(c):
    q = questions(c)
    short = q["where"]
    sentence = short.replace("one short phrase","one short sentence")
    assert short!=sentence
    subject = f"This {SETS[c][1]} has one annotated defect."
    task = short[len(subject):]
    assert short.startswith(subject+" Give the ")
    return dict(short=short,KW=q["KW"],WK=q["WK"],sentence=sentence,
         shape=subject+" Describe the shape of the entire product in one short phrase."+task,
         relative=subject+task.replace("within the image","relative to the center of the image"))


def new_rows(base,lock):
    assert read(lock)["inputs"][0]==base
    pilot = {r["ticket"] for r in jobs(lock)}
    data = [r for r in queries(base) if r["ticket"] not in pilot]
    assert len(data)==48
    return data


def call(rd,p,ts,v,idx,name,check=False):
    z = rd.run(p,ts,v,idx,name,(0,3,5) if check else (),LIMIT)
    return {q:dict(tokens=t["tokens"],raw=t["raw"],stop=t["stop"]) for q,t in zip(KEYS,z,strict=True)}


@torch.inference_mode()
def main():
    m,part = sys.argv[1:]
    ids = parents()
    e,rd = setup(m,ids,("A","B"))
    k = 2 if m=="7B" else 1
    base,lock,prior = ids[0],ids[k],ids[k+1]
    assert read(prior)["model"]==m and read(prior)["inputs"][0]==base and read(prior)["fold"]==part
    previous = {r["ticket"]:r for r in read_jsonl(parent_file(prior,"edits.jsonl"))}
    work = [r for r in new_rows(base,lock) if r["ticket"] in previous]
    assert len(work)==24
    begin = time.monotonic()
    ctrl = {}
    with (OUT/"fresh.jsonl").open("x") as f:
        for i,r in enumerate(work):
            expired()
            im,p,n,z = prepare(e,r)
            c = r["category"]
            prev = previous[r["ticket"]]
            assert prev["image"]==r["sha256"]
            rec = dict(ticket=r["ticket"],digest=r["sha256"],repair=p["repair"],templates={},arms={})
            q = follow(c)
            assert tuple(q)==KEYS
            ts = [make(e,p,t,True,im if c not in ctrl else None) for t in q.values()]
            rec["templates"]["392"] = [t["template"] for t in ts]
            for arm,v,ix in variants(p["visual"],z):
                if arm not in ARMS:
                    continue
                assert tensor_hash(v)==prev["arms"][arm]["content"] and ix.tolist()==prev["arms"][arm]["ids"]
                mode = "recovered" if p["repair"] and arm=="full" else arm
                rec["arms"][arm] = call(rd,p,ts,v,ix,mode,not i)
            # 196 square always starts from the original RGB instead of a second resize.
            low = rgb(r)
            s = e.prepare(low,196,taps=(16,))
            rec["low_repair"] = recover(e,s)
            rec["small"] = tensor_hash(s["visual"])
            tt = [make(e,s,t,True) for t in q.values()]
            rec["templates"]["196"] = [t["template"] for t in tt]
            assert rec["templates"]["392"]==rec["templates"]["196"]
            j = torch.arange(s["n"],device=e.device)
            assert len(j)==49 and torch.equal(tt[0]["ids"],e.inputs(low,196,q["short"])["ids"])
            rec["arms"]["small"] = call(rd,s,tt,s["visual"],j,"recovered" if rec["low_repair"] else "full",not i)
            print(json.dumps(rec,ensure_ascii=False,separators=(",",":")),file=f,flush=True)
            if c not in ctrl:
                tt = [make(e,p,t,False) for t in q.values()]
                ctrl[c] = call(rd,p,tt,v[:0],ix[:0],"blind")
            print(i+1,len(work),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==99
    save("blind.json",ctrl)
    save("summary.json",dict(inputs=ids,base=base,lock=lock,prior=prior,n=len(work),model=m,part=part,
         questions={c:follow(c) for c in ctrl},arms=FRESH,keys=KEYS,cap=LIMIT,calls=rd.calls,
         checks=rd.checks,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
