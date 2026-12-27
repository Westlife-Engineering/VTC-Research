"""R122. Fresh tower queries on 616. Join only on identical model inputs of one image."""
import torch

from control import append,digest
import frontend as fe
import resolution_assets as lib
from resolution_path import route
from resolution_verify import SPECS,MATCH,CROSS,FRACTION,LEGACY,validate
from route_arms import canonical
from runio import Shard,product,rows,rgb,sha_tensor
import simple_medoid
from support import check_refs
from worker import balanced


def read(host,p,order,audit):
    keep=canonical(order,p,len(order)) if order is not None else None
    sc,y,n,pos=fe.score(host,p,keep,audit=audit)
    result=dict(score=sc,yes=y,no=n,position_hash=sha_tensor(pos))
    if keep is not None:
        x=p.hidden[0,p.qpos[keep]]
        assert x.shape==(len(order),3584) and torch.equal(x,p.query[keep])
        result["active_sha"]=sha_tensor(x)
    return result


def audit_parent(host,im,old):
    p=fe.prepare(host,im,fe.TAP,edge=672,check=True)
    fe.audit_preparation(host,p,im)
    joint,info=route(p,old.raw,old.cut,{LEGACY:("auto",192)},inspect=True)
    order,t=joint[LEGACY]
    target,base=old.pick(p,inspect=True)
    assert order.tolist()==target.tolist()
    for key in ("maps_sha","merger_sha","gram_sha"):
        assert info[key]==base[key]
    for key in ("steps","tracks","action","branch","x","signals","bank_bytes","residual_used","local_used"):
        assert t[key]==base[key]
    return dict(**fe.prompt_signature(p),order=order.tolist(),**t,**read(host,p,order,True),
                **{k:info[k] for k in ("maps_sha","merger_sha","gram_sha")})


def evaluate(host,im,old,matched,meta,audit):
    p=fe.prepare(host,im,fe.TAP,edge=616,check=audit)
    sig=fe.prompt_signature(p)
    assert sig["grid"]==[22,22] and sig["text_rows"]==37 and sig["n"]==484
    results,book=route(p,matched,meta["cut"],{a:v for a,v in SPECS.items() if a!=CROSS},inspect=True)
    cross,foreign=route(p,old.raw,old.cut,{CROSS:SPECS[CROSS]},inspect=True)
    results.update(cross)
    rows_out=[]
    cache={}
    ledger=dict(matched=book,cross=foreign,certificate=meta["signature"],bank672=old.metadata["bank_signature"])
    if audit:
        assert host.options(p,["Yes","No"])==[9454,2753]
        ledger.update(original=audit_parent(host,im,old),full=read(host,p,None,True),single=[])
    for a,spec in SPECS.items():
        order,t=results[a]
        info=foreign if a==CROSS else book
        idx=tuple(sorted(order.tolist()))
        if idx not in cache:
            cache[idx]=(a,read(host,p,order,audit))
        source,ans=cache[idx]
        if audit:
            raw,cut=(old.raw,old.cut) if a==CROSS else (matched,meta["cut"])
            actual,inv=route(p,raw,cut,{a:spec},inspect=False)
            ids,test=actual[a]
            assert test==t and ids.tolist()==order.tolist()
            assert read(host,p,ids,False)==ans
            assert inv["bank_bytes"]==t["bank_bytes"] and inv["residual_used"]==t["residual_used"]
            if spec[0]=="auto":
                assert inv["gate"]==info["gate"] and inv["pool"]==info["pool"]
            else:
                assert inv["gate"] is inv["pool"] is None and inv["loaded"]==["merger"]
            ledger["single"].append(digest([a,ids.tolist(),test,ans]))
        rows_out.append(dict(arm=a,order=order.tolist(),selected=list(idx),readout_arm=source,**sig,**ans,**t,
                             gate=info["gate"],gate_pool=info["pool"],gate_cut=info["cut"],
                             hit=None,defect=None,coverage=None))
    return rows_out,ledger,len(cache)


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg,ex.f)
    refs=check_refs()
    fe.prewarm()
    host=fe.Host()
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    file,proof=ex.w/"predictions.jsonl",ex.w/"libraries.jsonl"
    last=None
    count=0
    for i,s in enumerate(data):
        key=product(s)
        if key!=last:
            old=simple_medoid.preload(key,LEGACY)
            matched,meta=lib.load(cfg["library"][key],key,refs[key])
            last=key
        with rgb(s) as im:
            pred,record,forwards=evaluate(host,im,old,matched,meta,cfg["audit"])
        count+=forwards
        for row in pred:
            append(file,dict(id=s["id"],role=s["role"],sha256=s["sha256"],**row))
        append(proof,dict(id=s["id"],product=key,**record))
        if not i or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=s["id"],forwards=count,peak=torch.cuda.max_memory_allocated())
    ex.finish([file,proof],arms=cfg["arms"],images=len(data),rows=len(SPECS)*len(data),primary_forwards=count,
              audit=cfg["audit"],id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
