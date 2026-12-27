"""R115. Compare angular updates on two frozen layouts. Never called by an online timer."""
from __future__ import annotations

import torch
from carrier_worker import Reader, switch
from control import append, digest
from frontend import Product, Host, Fields, prepare, audit_preparation, prompt_signature, read_cache
from route_arms import pick
from runio import Shard, rows, rgb, product, sha_tensor
from worker import balanced, get_cache, mask_evidence

import angular_rows as ar
from angular_verify import ARMS, LAYOUTS, MODES, validate


def represent(f):
    nn=f.indices
    assert nn.dtype==torch.int64 and nn.shape==(576,10)
    first=nn[:,0].contiguous()
    # R01 cache stores the stable neighbor IDs. Gather the *raw*, unnormalized
    # BF16 winner at each query position, independently of the position layout.
    ref=f.bank.raw["merger"].index_select(0,first.cpu()).to(f.p.query.device)
    values,meta=ar.build(f.p.query,ref)
    assert set(values)==set(MODES)
    assert meta["query_sha"]==sha_tensor(f.p.query) and meta["reference_sha"]==sha_tensor(ref)
    return ref,values,dict(nn_sha=sha_tensor(first),distance_sha=sha_tensor(f.a),info=meta)


def evaluate(host,p,f,audit,inspect):
    ref,values,meta=represent(f)
    if inspect:
        meta["audit"]=ar.audit(p.query,ref,values,meta["info"])
    q=prompt_signature(p)
    reader=Reader(host,audit)
    preds=[]
    original={}
    # Never reuse a readout solely because the selected indices agree.
    for layout,baseline in LAYOUTS.items():
        indices,_=pick(f,baseline,k=192)
        selected=sorted(indices.tolist())
        assert len(selected)==len(set(selected))==192
        if audit:
            original[baseline]=reader.read(p,selected,baseline)
        for mode in MODES:
            name=f"a115_{layout}_{mode}"
            shaped=switch(p,values[mode])
            assert sha_tensor(shaped.query)==meta["info"]["modes"][mode]["sha256"]
            row=reader.read(shaped,selected,name)
            assert not audit or row["position_hash"]==original[baseline]["position_hash"]
            preds.append(dict(arm=name,branch="single",layout=layout,mode=mode,selected=selected,k=192,
                transformed_sha=meta["info"]["modes"][mode]["sha256"],**q,**row))
    assert q==prompt_signature(p)
    assert [r["arm"] for r in preds]==ARMS
    return preds,dict(**meta,baseline=original),reader.calls


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    audit=cfg["audit"]
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    cache=get_cache(cfg["reference_run"])
    host=Host()
    log,proof=ex.w/"predictions.jsonl",ex.w/"rows.jsonl"
    bank=None
    count=primary=0
    checked=set()
    for i,s in enumerate(data):
        sid,k=s["id"],product(s)
        if bank is None or bank.name!=k:
            bank=Product(k,{"merger"})
        rec=cache[sid]
        assert s["sha256"]==rec["image"]
        p0,f0=read_cache(host,bank,sid,rec["file"])
        assert rec["signature"]==prompt_signature(p0)
        if audit:
            with rgb(s) as im:
                p=prepare(host,im,check=True)
                audit_preparation(host,p,im)
            f=Fields(p,bank)
            assert all(torch.equal(getattr(p,key),getattr(p0,key)) for key in
                       ("inputs","pos","mask","qpos","query","hidden"))
            assert torch.equal(f.a,f0.a) and torch.equal(f.indices,f0.indices)
        else:
            p,f=p0,f0
        key=(k,s["role"])
        preds,witness,calls=evaluate(host,p,f,audit,audit or key not in checked)
        checked.add(key)
        append(proof,dict(id=sid,bank=bank.source_sha,cache_sha=rec["file"],primary=calls,**witness))
        for r in preds:
            append(log,dict(id=sid,role=s["role"],sha256=s["sha256"],**r,**mask_evidence(s,r["selected"])))
        count+=len(preds)
        primary+=calls
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(id=sid,rows=i+1,total=len(data),predictions=count,
                        primary_forwards=primary,peak=torch.cuda.max_memory_allocated())
        del p,p0,f,f0,preds,witness
    ex.finish([log,proof],images=len(data),rows=count,primary_forwards=primary,
              grids=len(checked),audit=audit,arms=ARMS,id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
