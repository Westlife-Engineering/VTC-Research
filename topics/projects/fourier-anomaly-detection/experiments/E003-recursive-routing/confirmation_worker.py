"""CB01. One complete independent RGB request for each arm, no predictive cache."""
from __future__ import annotations

import torch
from control import append, digest
from frontend import Host
from runio import Shard,rows,rgb,product
from worker import balanced
from online import Online
from confirmation_verify import evidence,validate


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    if cfg["level"]=="complete":
        from confirmation_gate import verified_rows
        data=verified_rows("B",cfg)
    else:
        data=rows(cfg["samples"])
    picked=balanced(data,ex.i,ex.n)
    arms=cfg["arms"]
    host=Host()
    log=ex.w/"predictions.jsonl"
    details=ex.w/"libraries.jsonl"
    key=machine=None
    seen=0
    for i,s in enumerate(picked):
        if product(s)!=key:
            key=product(s)
            del machine
            machine=Online(arms,[key],cfg["k"],cfg["extensions"])
            append(details,dict(product=key,resident_bytes=machine.resident,library=machine.meta,
                                execution_payload_bytes=machine.execution_payload_bytes))
        with rgb(s) as image:
            image.load()
            assert image.mode=="RGB"
            for arm in arms:
                result=machine.request(host,image,key,arm)
                torch.cuda.synchronize()
                row=machine.describe(result,key,arm)
                del result
                append(log,dict(id=s["id"],sha256=s["sha256"],role=s["role"],arm=arm,
                                **row,**evidence(arm,row["selected"],s)))
                seen+=1
        if i==0 or (i+1)%10==0 or i+1==len(picked):
            ex.progress(rows=i+1,total=len(picked),id=s["id"],primary_forwards=seen,
                        peak=torch.cuda.max_memory_allocated())
    ex.finish([log,details],arms=arms,images=len(picked),rows=seen,primary_forwards=seen,
              id_hash=digest([s["id"] for s in picked]),level=cfg["level"])


if __name__=="__main__":
    main()
