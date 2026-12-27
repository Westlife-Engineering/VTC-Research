"""MF05. Rotate the same candidate strings while keeping answer letters in alphabetic order."""
import json
import sys
import time

import torch

from common import OUT, expired, save, sha
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import panel
from multitask.prior import bare
from multitask.read import prepare, variants
from multitask.vqa import ABC, Answer, template
from scorecard import parents, read


ARMS = ("full","reference","mean","local","text")


def rotate(q,j):
    options = q["options"]
    n = len(options)
    seq = [(i+j)%n for i in range(n)]
    assert n in (2,4) and sorted(seq)==list(range(n))
    def render(order):
        return "".join(ABC[i]+". "+options[p]+"\n" for i,p in enumerate(order))
    original = render(range(n))
    assert q["prompt"].endswith(original)
    prefix = q["prompt"][:-len(original)]
    result = prefix+render(seq)
    assert (j%n!=0) or (result==q["prompt"])
    return result,seq


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    rows = panel(parents()[0],part,src)
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    precision,n = [],0
    with (OUT/"cycle.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            im,p,ref,z = prepare(e,r)
            for role,item in (("query",p),("normal",ref)):
                if item["repair"]:
                    precision.append(dict(index=i,role=role,**item["repair"]))
            source = {name:(v,ix) for name,v,ix in variants(p["visual"],ref["visual"],z) if name in ARMS}
            source["text"] = (p["visual"][:0],source["full"][1][:0])
            g = dict(id=r["id"],questions=[q["id"] for q in r["questions"]],
                     content={k:tensor_hash(v) for k,(v,ix) in source.items() if len(ix)},
                     selected={k:ix.tolist() for k,(v,ix) in source.items() if len(ix)},cycles=[])
            for j in range(4):
                prompts,perms = zip(*(rotate(q,j) for q in r["questions"]))
                ts = [template(e,p,im,x,i==0) for x in prompts]
                raw = [bare(e,x) for x in prompts]
                answers = {}
                for a in ARMS:
                    v,ix = source[a]
                    check = (0,len(ts)-1) if not i and not j and a in ("full","local") else ()
                    answers[a] = rd.run(p,raw if a=="text" else ts,v,ix,a,check)
                g["cycles"].append(dict(index=j,perm=perms,prompts=[sha(x.encode()) for x in prompts],
                                        template=[t["template"] for t in ts],bare=[t["template"] for t in raw],
                                        arms=answers))
            n += len(r["questions"])
            print(json.dumps(g,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),n,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=parents(),panel=parents()[0],part=part,src=src,n=len(rows),
                             model=model,questions=n,calls=rd.calls,tokens=rd.ids,precision=precision,
                             arms=ARMS,checks=rd.checks,side=392,cap=8,cycles=4,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
