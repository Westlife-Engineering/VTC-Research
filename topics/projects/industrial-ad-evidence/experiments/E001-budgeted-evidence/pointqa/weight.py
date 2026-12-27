"""NL04. Visual key weights during autoregressive box generation."""
import json
import sys
import time

import torch

from attentionqa.decode import access
from common import OUT,expired,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer
from pointqa.anchor import options
from pointqa.box_read import PROMPT,CAP
from pointqa.read import point_template
from reallocateqa.multiread import locations
from scorecard import parents,read

ARMS=("mean","post","visual","both","repeat","discount")


@torch.inference_mode()
def main():
    group,=sys.argv[1:]
    ids=parents()
    h=read(ids[2])
    assert group in ("01","23") and h["sources"]==group and h["panel"]==ids[0]
    assert h["model"]=="7B" and h["prompt"]==PROMPT and h["cap"]==CAP
    jobs=[r for r in panel(ids[0],"rest",group) if r["status"]=="abnormal"]
    assert len(jobs)==40
    e=Sharded(read(ids[1])["source"])
    rd=Answer(e)
    start=time.monotonic()
    with (OUT/"boxes.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            im,p,n,values=prepare(e,r)
            t=point_template(e,p,im,PROMPT)
            design=locations(values.tolist())
            arms=options(p["visual"],n["visual"],design)
            sample=dict(id=r["id"],image=r["sha256"],reference=r["reference_sha256"],
                        visual=tensor_hash(p["visual"]),refvis=tensor_hash(n["visual"]),
                        repair=p["repair"],normal_repair=n["repair"],prefix=t["prefix"],
                        template=t["template"],text=t["text"],arms={},replay={})
            for a in ARMS:
                base="dup.group" if a in ("repeat","discount") else "mean"
                x,ix=arms[base]
                with access(e,a,t["prefix"],len(ix)) as calls:
                    ans,=rd.run(p,[t],x,ix,a,cap=CAP)
                assert len(calls)==len(ans["tokens"]) and calls[0]==t["text"]+len(ix)
                sample["arms"][a]=dict(base=base,content=tensor_hash(x),selected=ix.tolist(),answer=ans,
                                      length=calls[0],steps=len(calls))
            if i in (0,20):
                for a in ("mean","dup.group"):
                    x,ix=arms[a]
                    ans,=rd.run(p,[t],x,ix,a,(0,),cap=CAP)
                    sample["replay"][a]=ans
            print(json.dumps(sample,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1),flush=True)
    save("summary.json",dict(inputs=ids,model="7B",panel=ids[0],sources=group,n=len(jobs),prompt=PROMPT,
         cap=CAP,arms=ARMS,calls=rd.calls,checks=rd.checks,side=392,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
