"""R104 real LM readout on replaced BF16 rows. Inputs to allocation contain no identity or masks."""
from __future__ import annotations

import base64
from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch

from control import append, digest
from frontend import (Host, Product, Fields, prepare, audit_preparation, prewarm,
                      read_cache, prompt_signature, score)
import partition_core as pc
from partition_verify import ARMS, spec, validate
from runio import Shard, rows, product, sha_tensor, rgb
from worker import balanced, get_cache, mask_evidence


def edge_squares(query):
    assert query.ndim == 2 and query.shape[0] == 576 and query.dtype == torch.bfloat16
    x = query.float()
    x = x / torch.linalg.vector_norm(x, dim=1, keepdim=True)
    pairs = pc.CELLS[:,np.asarray(pc.PAIRS)]
    idx = torch.as_tensor(pairs, device=x.device, dtype=torch.long)
    z = x[idx[:,:,0]] - x[idx[:,:,1]]
    d2 = z.square().sum(-1).cpu().numpy()
    assert d2.shape == (144,6) and d2.dtype == np.float32 and np.isfinite(d2).all()
    return d2


def static_groups():
    members = np.full((192,4),-1,np.int64)
    members[:,:3] = np.arange(576).reshape(8,3,24).transpose(0,2,1).reshape(192,3)
    return members[:,1].copy(), members


def by_risk(d2, risk):
    assert risk.shape == (576,) and risk.dtype == np.float32 and np.isfinite(risk).all()
    weight = risk[pc.CELLS].max(axis=1)
    counts = np.ones(144,np.int64)
    counts[np.argsort(-weight,kind="stable")[:48]] = 2
    return pc.given(d2, counts)


def code(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype="<f4").tobytes()).decode("ascii")


def layout_bytes(plan):
    assert plan.anchors.shape == (192,)
    assert np.array_equal(plan.cluster[plan.members[plan.members>=0]],np.repeat(np.arange(192),plan.sizes))
    assert np.array_equal((plan.members>=0).sum(axis=1),plan.sizes)
    body = b"".join(v.astype("<i2").tobytes() for v in (plan.counts,plan.labels,plan.anchors,plan.members))
    return dict(partition_sha=sha256(body).hexdigest(),loss=plan.loss)


def allocate(query, risk):
    d2 = edge_squares(query)
    plans = pc.solve(d2)
    plans["risk"] = by_risk(d2, risk)
    witness = dict(edges=code(d2),risk=code(risk),solutions={m:layout_bytes(q) for m,q in plans.items()})
    groups = {m:(q.anchors,q.members) for m,q in plans.items()}
    groups["static"] = static_groups()
    return groups, witness


def means(query, members):
    # Group IDs are original token indices. Row 576 is the additive identity.
    assert members.shape == (192,4) and members.dtype == np.int64
    assert query.ndim == 2 and len(query) == 576 and query.dtype == torch.bfloat16
    assert np.all((members >= -1) & (members < 576)) and np.all(members[:,0]>=0)
    idx = torch.as_tensor(np.where(members<0,576,members),device=query.device)
    padded = torch.cat((query.float(),query.new_zeros((1,query.size(1)),dtype=torch.float32)))
    a,b,c,d = padded[idx].unbind(1)
    size = idx.ne(576).sum(1,keepdim=True).float()
    return (((a+b)+(c+d))/size).to(query.dtype)


def layout(p, anchors, members, how):
    assert how in ("mean","medoid") and anchors.shape == (192,) and anchors.dtype == np.int64
    assert 0<=anchors[0] and anchors[-1]<576 and (np.diff(anchors)>0).all()
    ids = torch.as_tensor(anchors, device=p.query.device)
    if how == "medoid":
        return p,ids,p.query.index_select(0,ids)
    value = means(p.query,members)
    q, h = p.query.clone(), p.hidden.clone()
    q.index_copy_(0,ids,value)
    h[0].index_copy_(0,p.qpos.index_select(0,ids),value)
    return replace(p,hidden=h,query=q),ids,value


def infer(host,p,risk,audit):
    signature = prompt_signature(p)
    groups,witness = allocate(p.query,risk)
    preds = []
    for arm,case in spec().items():
        mode,how = case["mode"],case["how"]
        anchors,members = groups[mode]
        changed,ids,active = layout(p,anchors,members,how)
        assert active.shape==(192,3584) and active.dtype==torch.bfloat16
        # Bind the receipt to the exact hidden rows consumed by compact().
        actual = changed.hidden[0,changed.qpos[ids]]
        assert torch.equal(active,actual) and torch.equal(active,changed.query[ids])
        if audit:
            assert torch.equal(p.hidden[0,p.qpos],p.query)
            assert torch.isfinite(active).all()
        s,yes,no,pos = score(host,changed,ids,audit=audit)
        assert np.isfinite((s,yes,no)).all() and pos.shape[-1]==229
        preds.append(dict(arm=arm,branch=mode,how=how,readout_arm=arm,score=s,yes=yes,no=no,
                          selected=anchors.tolist(),k=192,position_hash=sha_tensor(pos),
                          active_sha=sha_tensor(actual),**signature))
    assert [r["arm"] for r in preds]==ARMS
    if audit:
        assert prompt_signature(p)==signature
    return preds,witness


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    audit = cfg["audit"]
    prewarm()
    host = Host()
    data = balanced(rows(cfg["samples"]),ex.i,ex.n)
    cached = get_cache(cfg["reference_run"])
    log,plans = (ex.w/path for path in ("predictions.jsonl","plans.jsonl"))
    bank = None
    count = 0
    for i,s in enumerate(data):
        sid = s["id"]
        name = product(s)
        if bank is None or bank.name!=name:
            bank = Product(name, {"merger"} if audit else set())
        record = cached[sid]
        assert record["image"]==s["sha256"]
        p0,f0 = read_cache(host,bank,sid,record["file"])
        assert prompt_signature(p0)==record["signature"]
        if audit:
            with rgb(s) as image:
                p = prepare(host,image,check=True)
                audit_preparation(host,p,image)
            f = Fields(p,bank)
            for key in ("inputs","mask","pos","query","hidden","qpos"):
                assert torch.equal(getattr(p,key),getattr(p0,key))
            assert torch.equal(f.a,f0.a)
        else:
            p,f = p0,f0
        assert f.a.shape==(576,) and f.a.dtype==torch.float32
        preds,proof = infer(host,p,f.a.cpu().numpy(),audit)
        append(plans,dict(id=sid,cache_sha=record["file"],**proof))
        for row in preds:
            annot = mask_evidence(s,row["selected"])  # anchor positions only
            append(log,dict(id=sid,role=s["role"],sha256=s["sha256"],**row,**annot))
            count+=1
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(id=sid,rows=i+1,total=len(data),predictions=count,
                        primary_forwards=count,peak=torch.cuda.max_memory_allocated())
        del p,f,p0,f0,preds,proof
    ex.finish([log,plans],images=len(data),rows=count,primary_forwards=count,
              id_hash=digest([s["id"] for s in data]),arms=ARMS,audit=audit)


if __name__=="__main__":
    main()
