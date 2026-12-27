"""R94 equivalence study. All four paths are independent RGB to host score calls."""
from __future__ import annotations

import torch

from control import append,digest
from frontend import Host,score
from mosaic_worker import capture
from online import Online
from overlap_check import validate
from overlap_verify import ARMS,check_fit,check_library,check_request,match_path
from route_arms import canonical
from runio import Shard,product,rgb,rows
from worker import balanced,mask_evidence


def process(online,host,image,s,arm,audit):
    key=product(s)
    bound=online.source[key,arm]
    with capture(host.vi,audit) as counts:
        p,order,info=bound.route(host,image,192,inspect=True)
    if audit:
        assert counts==[2304]*34+[576]
        assert host.options(p,["Yes","No"])==[9454,2753]
    keep=canonical(order,p,192)
    answer=score(host,p,keep,audit=audit)
    torch.cuda.synchronize()
    row=online.describe((p,keep,info,answer),key,arm)
    row.update(role=s["role"],id=s["id"],sha256=s["sha256"],arm=arm,
               order=order.tolist(),readout_arm=arm,**mask_evidence(s,row["selected"]))
    meta=online.meta[arm][key]
    check_request(row,meta,audit=True)
    check_fit(key,row,meta)
    if audit:
        # Exercise the actual timed path, including the lack of inspect instrumentation.
        with capture(host.vi,True) as v:
            response=online.request(host,image,key,arm)
        torch.cuda.synchronize()
        assert v==[2304]*34+[576]
        actual=online.describe(response,key,arm)
        actual.update(role=s["role"],id=s["id"],sha256=s["sha256"],arm=arm)
        check_request(actual,meta)
        check_fit(key,actual,meta)
        match_path(actual,row)
    return row


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    host=Host()
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    audit=cfg["audit"]
    log=ex.w/"predictions.jsonl"
    meta=ex.w/"products.jsonl"
    active=None
    for i,s in enumerate(data):
        key=product(s)
        if active!=key:
            active=key
            bank=Online(ARMS,[key],192,cfg["extensions"])
            frozen={a:bank.meta[a][key] for a in ARMS}
            for a,m in frozen.items():
                check_library(a,key,m)
            append(meta,dict(product=key,library=frozen,execution_payload_bytes=bank.execution_payload_bytes))
        with rgb(s) as image:
            image.load()
            for a in ARMS:
                append(log,process(bank,host,image,s,a,audit))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),predictions=(i+1)*len(ARMS),
                        peak=torch.cuda.max_memory_allocated(),id=s["id"])
    count=len(data)*len(ARMS)
    ex.finish([log,meta],images=len(data),rows=count,primary_forwards=count,
              audited_online=count if audit else 0,id_hash=digest([s["id"] for s in data]),
              arms=ARMS,audit=audit)


if __name__=="__main__":
    main()
