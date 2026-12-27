"""OF02. Counterbalance both claims, the field under review, and the polarity of the question."""
from itertools import product
import json
import sys
import time

import torch

from amend.design import external,HALVES
from amend.panel import SETS,queries
from amend.read import variants,CAP,METHODS,SIZE
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from multitask.read import prepare
from scorecard import parents,read

TERMS = ("Yes","No")
FACTS = ("type","location")
WAYS = ("correct","incorrect")


def key(f,p,v,b):
    # v=0,1 is the stated value of the requested field.
    # b=-1 omits the other field, b=0,1 set its literal value.
    return f"{f}.{p}.{v}.{b}"


def fields(code):
    return code//2,code%2


def claims(c,reverse=False):
    axis,obj,_,types = SETS[c]
    candidates = types,HALVES[axis]
    intro = f"This {obj} has exactly one annotated defect. Use the image frame for location. "
    out = {}
    for f,p,v,b in product(range(2),range(2),range(2),(-1,0,1)):
        fact = FACTS[f]
        if b==-1:
            statement = f"Defect {fact}: {candidates[f][v]}."
        else:
            t,l = (v,b) if f==0 else (b,v)
            parts = (f"Defect type: {types[t]}.",f"Defect location: {candidates[1][l]}.")
            statement = " ".join(parts[::-1] if reverse else parts)
        out[key(f,p,v,b)] = (intro+"Draft inspection report. "+statement+
           f" Check only the defect {fact}. Is the stated {fact} {WAYS[p]}? Answer Yes or No only.")
    assert len(set(out.values()))==len(out)==24
    return out


def answer(z):
    s = z["raw"].strip()
    if z["stop"]!="eos":
        return -1
    for i,t in enumerate(TERMS):
        if s in (t,t+"."):
            return 1-i
    return -1


def ask(rd,p,ts,v,ix,name,check):
    out = {}
    keys = list(ts)
    for start in range(0,len(keys),6):
        batch = keys[start:start+6]
        qc = (0,5) if check else ()
        ans = rd.run(p,[ts[k] for k in batch],v,ix,name,qc,CAP)
        out.update(dict(zip(batch,ans,strict=True)))
    return out


@torch.inference_mode()
def main():
    model,fold,*mode = sys.argv[1:]
    assert mode in ([],["reverse"])
    reverse = bool(mode)
    ids = parents()
    base = ids[2 if model=="7B" else 1]
    h = read(base)
    assert h["model"]==model and h["fold"]==fold and h["inputs"][0]==ids[0]
    prior = read_jsonl(parent_file(base,"edits.jsonl"))
    jobs = [r for r in queries(ids[0]) if list(SETS).index(r["category"])%2==int(fold)]
    assert len(jobs)==len(prior)==36
    e,rd = setup(model,ids,TERMS)
    control = {}
    begin = time.monotonic()
    with (OUT/"checks.jsonl").open("x") as file:
        for i,(r,x) in enumerate(zip(jobs,prior,strict=True)):
            expired()
            assert r["ticket"]==x["ticket"] and r["sha256"]==x["image"]
            im,p,n,z = prepare(e,r)
            c = r["category"]
            qs = claims(c,reverse)
            if c not in control and reverse:
                for a,b in zip(qs.values(),claims(c).values(),strict=True):
                    inp = lambda t: sorted(e.tokenizer.encode(t,add_special_tokens=False))
                    assert inp(a)==inp(b)
            ts = dict(zip(qs,templates(e,p,im,qs.values(),True,TERMS,c not in control),strict=True))
            row = dict(ticket=r["ticket"],image=r["sha256"],template={k:t["template"] for k,t in ts.items()},arms={})
            for arm,v,ix in variants(p["visual"],z):
                assert tensor_hash(v)==x["arms"][arm]["content"]
                assert ix.tolist()==x["arms"][arm]["ids"] and len(ix)==SIZE[arm]
                name = "recovered" if arm=="full" and p["repair"] else arm
                row["arms"][arm] = ask(rd,p,ts,v,ix,name,not i)
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=file,flush=True)
            if c not in control:
                control[c] = {}
                for j in range(-1,4):
                    header = "" if j<0 else external(c,j)
                    raw = [header+q for q in qs.values()]
                    tt = dict(zip(qs,templates(e,p,None,raw,False,TERMS,True),strict=True))
                    control[c][str(j)] = ask(rd,p,tt,v[:0],ix[:0],"text",False)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==4*(4*len(jobs)+5*len(control))
    save("controls.json",control)
    save("summary.json",dict(inputs=ids,base=base,model=model,n=len(jobs),fold=fold,reverse=reverse,categories=list(control),
        sizes=SIZE,cap=CAP,words=TERMS,tokens=rd.ids,checks=rd.checks,calls=rd.calls,
        questions={c:claims(c,reverse) for c in control},peak=[torch.cuda.max_memory_allocated(i)
        for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
