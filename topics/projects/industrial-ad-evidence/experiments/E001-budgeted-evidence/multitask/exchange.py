"""MF02a. Causal exchange at the language boundary. Oracle boxes are never used for MF01."""
import json
import sys
import time

import torch

from common import OUT, expired, save
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import panel
from multitask.read import prepare, selectors
from multitask.regions import cells, plan
from multitask.release import BOX, load
from multitask.vqa import Answer, template
from scorecard import parents, read


def mixture(query,normal,region,score):
    ids,tiles,grid,_,_ = selectors(score)
    for name in ("full","mean"):
        ix = ids if name=="full" else grid
        q,n = [(x if name=="full" else x[tiles].float().mean(1).half()) for x in (query,normal)]
        yield name+".query",ix,q
        yield name+".normal",ix,n
        for label in ("target","control"):
            selected = region[label] if name=="mean" else cells(region[label])
            assert len(set(selected))==(4 if name=="mean" else 16)
            for src,a,b in (("drop",q,n),("add",n,q)):
                m = a.clone()
                m[selected] = b[selected]
                yield ".".join((name,src,label)),ix,m


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    group = [r for r in panel(parents()[0],part,src) if r["status"]=="abnormal"]
    boxes = load("mmad_bbox.json",BOX)
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    reader = Answer(e)
    begin = time.monotonic()
    n,q,skipped = 0,0,0
    precision = []
    with (OUT/"exchange.jsonl").open("x") as f:
        for i,row in enumerate(group):
            expired()
            region = plan(boxes[row["id"]])
            data = dict(id=row["id"],image=row["sha256"],normal=row["reference_sha256"],region=region)
            if region["eligible"]:
                im,p,r,score = prepare(e,row)
                for origin,item in (("query",p),("normal",r)):
                    if item["repair"]:
                        precision.append(dict(index=i,origin=origin,**item["repair"]))
                ts = [template(e,p,im,v["prompt"],n==0) for v in row["questions"]]
                data.update(questions=[v["id"] for v in row["questions"]],template=[v["template"] for v in ts],arms={})
                for a,ix,u in mixture(p["visual"],r["visual"],region,score):
                    check = (0,len(ts)-1) if not n and a in ("full.query","mean.drop.target") else ()
                    answers = reader.run(p,ts,u,ix,"full" if a=="full.query" else a,check)
                    data["arms"][a] = dict(content=tensor_hash(u),answers=answers,selected=ix.tolist())
                q += len(ts)
                n += 1
            else:
                skipped += 1
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%4==0:
                print(i,len(group),n,q,skipped,row["source"],round(time.monotonic()-begin,2))
    assert n+skipped==len(group) and reader.calls==n*12 and n>0
    save("summary.json",dict(model=model,inputs=parents(),panel=parents()[0],part=part,src=src,n=n,
                             skipped=skipped,q=q,precision=precision,calls=reader.calls,tokens=reader.ids,
                             checks=reader.checks,cap=8,side=392,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
