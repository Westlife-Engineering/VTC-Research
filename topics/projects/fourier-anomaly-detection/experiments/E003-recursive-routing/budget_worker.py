"""R109. Alter the number of steps while holding the action and trajectory fixed."""
from __future__ import annotations

import numpy as np
import torch

from budget_source import ACTIONS, PARENT, foreground, lookup
from budget_anchors import RAW, plan
from budget_verify import GATE_FIELDS, validate
from control import append, digest
from frontend import (Host, Product, Fields, TAP, audit_preparation, prepare, prewarm,
                      prompt_signature, read_cache, score)
from ivt.route import uniform
from route_arms import greedy, canonical
from runio import Shard, product, rgb, rows, sha_tensor
import simple_medoid
from worker import balanced, get_cache, mask_evidence


def fresh(host,bank,route,image,record,p0):
    p=prepare(host,image,TAP,check=True)
    audit_preparation(host,p,image)
    for key in ("inputs","mask","query","qpos","hidden","pos"):
        assert torch.equal(getattr(p,key),getattr(p0,key))
    order,trace=route.pick(p,72,inspect=True)
    b=record["branch"]
    assert trace["branch"]==b and trace["action"]==ACTIONS[b] and trace["steps"]==72
    assert order.tolist()==record[b][:72]
    f=Fields(p,bank)
    for side,action in ACTIONS.items():
        actual,_=greedy(f,action,192)
        assert actual.tolist()==record[side]
    gate={k:trace[k] for k in (*GATE_FIELDS,"steps","tracks")}
    return p,f,dict(gate,order=order.tolist(),**prompt_signature(p))


def evaluate(host,p,dataset,orders,fields=None):
    audit=fields is not None
    signature=prompt_signature(p)
    b=orders["branch"]
    for arm,(side,k) in plan(dataset,b).items():
        priority=uniform(24,24,k) if side=="U" else np.array(orders[side][:k],dtype=np.int64)
        if audit and side!="U":
            actual,trace=greedy(fields,ACTIONS[side],k)
            assert trace["steps"]==k and np.array_equal(actual,priority)
        ids=canonical(priority,p,k)
        current=p.hidden[0,p.qpos[ids]]
        assert current.shape==(k,3584) and torch.equal(current,p.query[ids])
        score0,yes,no,pos=score(host,p,ids,audit=audit)
        assert pos.shape[-1]==k+37 and np.isfinite(score0)
        yield dict(arm=arm,branch=side,gate=b,k=k,selected=ids.tolist(),score=score0,yes=yes,no=no,
                   position_hash=sha_tensor(pos),active_sha=sha_tensor(current),readout_arm=arm,
                   order=priority.tolist(),action=ACTIONS.get(side,"uniform"),**signature)


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg,ex.f)
    audit=cfg["audit"]
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    orders=lookup(foreground(cfg),[s["id"] for s in data])
    cached=get_cache(cfg["reference_run"])
    prewarm()
    host=Host()
    log=ex.w/"predictions.jsonl"
    gates=ex.w/"gates.jsonl"
    bank=None
    n=0
    for i,s in enumerate(data):
        sid,key=s["id"],product(s)
        if bank is None or key!=bank.name:
            bank=Product(key,{"merger"} if audit else set())
            route=simple_medoid.bind(bank,PARENT) if audit else None
        rec=cached[sid]
        ranking=orders.pop(sid)
        assert ranking["role"]==s["role"] and ranking["sha256"]==s["sha256"]==rec["image"]
        p0,_=read_cache(host,bank,sid,rec["file"])
        assert prompt_signature(p0)==rec["signature"]
        if audit:
            with rgb(s) as image:
                p,fields,gate=fresh(host,bank,route,image,ranking,p0)
            append(gates,dict(id=sid,role=s["role"],sha256=s["sha256"],**gate))
        else:
            p,fields=p0,None
        for r in evaluate(host,p,s["dataset"],ranking,fields):
            append(log,dict(id=sid,role=s["role"],sha256=s["sha256"],**r,**mask_evidence(s,r["selected"])))
            n+=1
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=sid,predictions=n,peak=torch.cuda.max_memory_allocated())
        del p,p0,fields
    assert not orders and n==len(data)*len(RAW)
    ex.finish([log,gates] if audit else [log],images=len(data),rows=n,primary_forwards=n,arms=RAW,
              id_hash=digest([s["id"] for s in data]),audit=audit,
              direct_routes=len(data)*(len(RAW)+2) if audit else 0)


if __name__=="__main__":
    main()
