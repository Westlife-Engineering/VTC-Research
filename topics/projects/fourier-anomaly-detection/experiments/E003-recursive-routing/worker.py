"""Quality-only multi-arm inference. Timed inference always uses a separate entry."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from frontend import (FULL,TAP,Host,Product,Fields,prepare,audit_preparation,
                      score,prompt_signature,prewarm,save_cache,read_cache,cache_path)
from control import R,E,get,now,sha,digest,put,append,packed
from runio import Shard,grouped,rgb,rows,product,sha_tensor
from route_arms import (BASE,ACTIONS,BANK_METHODS,CORE,P61,MERGER,AP192,
                        pick,needs,canonical,check_grid,validate_legacy,row_signature)


def mask_evidence(record,selected):
    if not record["label"]:
        return {"hit":None,"defect":None,"coverage":None}
    ids,area=record["target"]
    assert len(ids)==len(set(ids))==len(area) and len(ids)>0 and min(ids)>=0 and max(ids)<576
    kept=set(selected) if selected else set(range(576))
    hit=len(kept.intersection(ids))
    coverage=sum(w for i,w in zip(ids,area,strict=True) if i in kept)/sum(area)
    return {"hit":hit,"defect":len(ids),"coverage":coverage}


def slice_data(data,i,n):
    # Preserve a declared order and partition by sample, never by answer.
    return [s for key,values in grouped(data).items() for s in values[i::n]]


def balanced(data,i,n):
    return sorted(data[i::n],key=product)


def get_cache(index_id):
    info=get(R/"runs"/index_id/"state.json")
    assert info["status"]=="verified" and info["receipt"]==sha(R/"runs"/index_id/"review.json")
    p=R/"runs"/index_id/"cache_index.json"
    assert get(p.parent/"review.json")["cache_index"]==sha(p)
    return get(p)


def infer_one(host,p,field,bank,arms,options,permuted,extra=None,prior=None):
    """No image path, labels, masks or sample ID cross the selection boundary."""
    k=options["k"]; audit=options["audit"]
    routes={};predictions=[]
    for arm in arms:
        if arm in CORE:
            order,info=pick(field,arm,k,permuted=permuted,inspect=True)
        else:
            order,info=extra(field,arm,k)
        if audit and arm in BANK_METHODS:
            validate_legacy(field,arm,order,info,k)
        routes[arm]=(order,info)
    check_grid(routes)
    evaluated={}
    signature=prompt_signature(p)
    assert signature["text_rows"]==37
    for arm,(order,info) in routes.items():
        keep=canonical(order,p,k)
        selected=sorted(order.tolist()) if order is not None else []
        tag=tuple(selected)
        if tag not in evaluated and prior is not None:
            assert not audit
            row=prior(signature,selected)
            if row is not None:
                name,reading=row
                evaluated[tag]=("@R01/"+name,reading)
        if tag not in evaluated or audit:
            out,yes,no,pos=score(host,p,keep,audit=audit)
            assert np.isfinite((out,yes,no)).all() and pos.shape[-1]==37+(k if tag else len(p.query))
            result=dict(score=out,yes=yes,no=no,position_hash=sha_tensor(pos))
            if tag in evaluated:
                assert evaluated[tag][1]==result
            evaluated[tag]=(arm,result)
        source,ans=evaluated[tag]
        entry=dict(arm=arm,**ans,**info,selected=selected,k=len(selected) if selected else len(p.query),
                   readout_arm=source,order=order.tolist() if order is not None else [],
                   **signature)
        predictions.append(entry)
    return predictions


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    arms=cfg["arms"]
    assert len(set(arms))==len(arms) and cfg["k"] in (192,72)
    prewarm()
    data=rows(cfg["samples"])
    picked=balanced(data,ex.i,ex.n)
    ids=[s["id"] for s in picked]
    assert ids and len(set(ids))==len(ids)
    fields=set();taps=set();extra=None
    if cfg.get("extension"):
        import importlib
        mod=importlib.import_module(cfg["extension"])
        extra=mod.pick
    for arm in arms:
        t,h=needs(arm) if arm in CORE else mod.needs(arm)
        fields.update(h);taps.update(t)
    if cfg["write_cache"]:
        taps.update(TAP);fields.update(("merger","layer8","layer16","layer24"))
    host=Host()
    cached=get_cache(cfg["cache_run"]) if cfg.get("cache_run") else {}
    shuffle=get(R/cfg["shuffle"]) if cfg.get("shuffle") else {}
    assert not ("shuffle" in arms) or set(shuffle)=={s["id"] for s in data}
    previous=None
    if cfg.get("reuse_index"):
        from reuse import Reader
        index=cfg["reuse_index"]
        previous=Reader(index["path"],index["sha"],source_run=index["source"])
    files=[]
    log=ex.w/"predictions.jsonl"; cachelog=ex.w/"cache.jsonl"
    files.append(log)
    if cfg["write_cache"]:
        files.append(cachelog)
    bank=None
    count=0; actual=0
    for i,s in enumerate(picked):
        name=product(s); sid=s["id"]
        if bank is None or bank.name!=name:
            bank=Product(name,fields)
        if cached:
            assert cached[sid]["image"]==s["sha256"]
            p,f=read_cache(host,bank,sid,cached[sid]["file"])
            assert prompt_signature(p)==cached[sid]["signature"]
        else:
            with rgb(s) as image:
                p=prepare(host,image,sorted(taps),check=cfg["audit"])
                if cfg["audit"]:
                    audit_preparation(host,p,image)
            f=Fields(p,bank)
        if cfg["write_cache"]:
            f.materialize()
            key=save_cache(sid,p,f)
            append(cachelog,dict(id=sid,file=key,image=s["sha256"],signature=prompt_signature(p)))
        prior=None if previous is None else lambda signature,selected: previous.lookup(sid,signature,selected)
        preds=infer_one(host,p,f,bank,arms,cfg,shuffle.get(sid),extra=extra,prior=prior)
        if cfg["audit"] and cfg["write_cache"]:
            p2,f2=read_cache(host,bank,sid,key)
            assert torch.equal(p2.hidden,p.hidden) and torch.equal(p2.pos,p.pos)
            replay=infer_one(host,p2,f2,bank,arms,{**cfg,"audit":False},shuffle.get(sid),extra=extra)
            for first,again in zip(preds,replay,strict=True):
                assert all(first[k]==again[k] for k in first if k!="readout_arm")
            del p2,f2
        for rec in preds:
            annot=mask_evidence(s,rec["selected"])
            append(log,dict(id=sid,role=s["role"],sha256=s["sha256"],**rec,**annot))
            count+=1
            actual+=int(rec["readout_arm"]==rec["arm"])
        if i==0 or i+1==len(picked) or (i+1)%10==0:
            ex.progress(id=sid,rows=i+1,total=len(picked),predictions=count,
                        primary_forwards=actual,peak=torch.cuda.max_memory_allocated())
        del p,f,preds
    if previous is not None:
        previous.close()
    ex.finish(files,images=len(ids),rows=count,id_hash=digest(ids),arms=arms,
              primary_forwards=actual,audit=cfg["audit"],cache=cfg["write_cache"])


if __name__=="__main__":
    main()
