"""R91. Rerun exact registered LM inputs, observe the output tensor before log_softmax."""
from __future__ import annotations
import math

import numpy as np
import torch

from control import append, digest
from frontend import Host, Product, TAP, prompt_signature, read_cache, score, prewarm
from raw_verify import partition, reader_for, INPUTS
from route_arms import canonical
from runio import Shard, product, rows, sha_tensor
from worker import get_cache


def observed(host, p, keep, audit):
    seen = []

    def observe(module, inputs, outputs):
        assert module is host.model.lm_head and isinstance(outputs, torch.Tensor)
        assert outputs.dtype == torch.bfloat16 and tuple(outputs.shape) == (1,229,152064)
        first = outputs[0,-1]
        # Detach only the two scalar results. Do not replace or mutate the projection.
        seen.append((float(first[9454]),float(first[2753])))

    listener = host.model.lm_head.register_forward_hook(observe)
    try:
        score0,yes,no,pos = score(host,p,keep,audit=False)
    finally:
        listener.remove()
    assert len(seen)==1
    y,n = seen[0]
    assert all(math.isfinite(x) for x in (score0,yes,no,y,n)) and score0==yes-no
    if audit:
        score1,y1,n1,pos1 = score(host,p,keep,audit=True)
        assert (score1,y1,n1)==(score0,yes,no) and torch.equal(pos,pos1)
    return dict(yes=yes,no=no,score=score0,position_hash=sha_tensor(pos),raw_yes=y,raw_no=n,raw=y-n)


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    prewarm()
    cache=get_cache(cfg["prompt_source"])
    host=Host()
    path=ex.w/INPUTS
    bank=None
    count=0
    with reader_for(cfg) as reader:
        group=partition(rows(cfg["samples"]),reader,ex.i,ex.n)
        for j,item in enumerate(group,1):
            sid=item["id"]
            row=reader[sid]
            key=product(item)
            if bank is None or key!=bank.name:
                # Product holds bank identity, no retrieval or label-dependent decision here.
                bank=Product(key,(),pin=False)
            assert row["sha256"]==cache[sid]["image"]==item["sha256"] and row["role"]==item["role"]
            assert row["cache_sha"]==cache[sid]["file"]
            p,field=read_cache(host,bank,sid,row["cache_sha"])
            signature=prompt_signature(p)
            assert signature==row["signature"]==cache[sid]["signature"]
            results=[]
            for g in row["groups"]:
                keep=canonical(np.asarray(g["selected"],dtype=np.int64),p,192)
                actual=observed(host,p,keep,cfg["audit"])
                assert all(actual[k]==g[k] for k in ("yes","no","score","position_hash"))
                results.append(dict(**actual,selection=digest(g["selected"]),arms=g["arms"]))
            append(path,dict(id=sid,sha256=row["sha256"],role=row["role"],signature=signature,
                             cache_sha=row["cache_sha"],groups=results))
            count+=len(results)
            if j==1 or j%10==0 or j==len(group):
                ex.progress(id=sid,rows=j,total=len(group),unique=count,peak=torch.cuda.max_memory_allocated())
            del p,field,keep
    ex.finish([path],images=len(group),rows=count,id_hash=digest([z["id"] for z in group]),
              arms=cfg["arms"],audit=cfg["audit"],primary_forwards=count)


if __name__=="__main__":
    main()
