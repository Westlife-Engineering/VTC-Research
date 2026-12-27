"""R27. Change only the normal residual on low LF. A and the gate always use every row."""
from __future__ import annotations
import numpy as np
import torch
from bank.router import EPS,NEIGHBORS,_nearest,_similarities,_residual_gram
from frontend import FULL_GRID,unit_rows,native
from route_arms import row_signature
from study import path_for
from runio import sha_tensor
from prototype_memory import load
import tracks
import live_cuts as lc
import joint

CHECK="r27_identity"
ARMS=["r27_full1","r27_small10","r27_small1","r27_mean","r27_shift","r27_zero"]
PARENT="c18_p_j"
LOW=lc.bg.old.LOW_FIXED


def needs(arm):
    assert arm in [CHECK,*ARMS]
    return lc.needs(PARENT)


def direction(query,center):
    assert query.dtype==center.dtype==torch.float32 and query.shape==center.shape
    delta=query-center
    norm=torch.linalg.vector_norm(delta,dim=1,keepdim=True)
    direction=torch.where(norm<EPS,query,delta/norm.clamp_min(EPS))
    return direction@direction.T,int((norm<EPS).sum().item())


def winners(q,means,*,verify=False):
    x=q@means.T
    ids=x.argmax(1)
    if verify:
        other=torch.argsort(x,dim=1,descending=True,stable=True)[:,0]
        assert torch.equal(ids,other)
    return ids


def neighbors(q,bank,*,verify=False):
    _,parts=_similarities(q,bank)
    idx=_nearest(parts)
    if verify:
        full=torch.cat(parts,dim=1)
        assert torch.equal(idx,torch.argsort(full,dim=1,stable=True)[:,:NEIGHBORS])
        assert torch.equal(idx[:,0],full.argmin(1))
    return idx


def original(f,k):
    maps=f.maps
    fit,_=lc._fit(f.bank,lc.NO_MEAN)
    branch,action,signals=lc.classify(PARENT,maps,fit,k)
    gram=f.gram
    if branch=="L":
        ref,detail=native.select(LOW,FULL_GRID,k,gram,maps[0],f.residual,trace=False)
        assert detail["action"]==action==LOW
    else:
        assert action==lc.JOINT
        ref,_=joint.select(maps[0],gram,k,"joint")
    common=dict(gate_arm=lc.NO_MEAN,signals=signals,branch=branch,action=action,steps=k,x=None,
                maps_sha=row_signature(maps),merger_sha=row_signature(maps[0]),gram_sha=row_signature(gram),
                original_sha=row_signature(ref))
    return dict(common=common,order=ref)


def geometry(f,state,check):
    if hasattr(f.bank,"_residual27"):
        means,ids=f.bank._residual27
    else:
        src=path_for("D27a","out/summary.json")
        means,ids=load(f.bank.name,src,pin=True)
        f.bank._residual27=(means,ids)
    raw=f.bank.raw["merger"]
    sub=raw.view(f.bank.n,576,-1)[ids].flatten(0,1).contiguous()
    small=unit_rows(sub.to(f.query.device))
    assert small.shape==means.shape==(4608,3584)
    q=f.query
    indices=neighbors(q,small,verify=check)
    proto=means.to(q.device,non_blocking=True)
    chosen=winners(q,proto,verify=check)
    full=f.indices
    if check:
        assert torch.equal(full,neighbors(q,f.normal,verify=True))
        # Match non-renormalized subtraction, including the exact epsilon fallback.
        for bank,ix in ((f.normal,full),(small,indices)):
            total=torch.zeros_like(q)
            for j in range(NEIGHBORS):total.add_(bank[ix[:,j]])
            verified,_=direction(q,total/NEIGHBORS)
            assert torch.equal(_residual_gram(q,bank,ix),verified)
    state.update(small=small,indices=indices,full=full,proto=proto,chosen=chosen)
    state["proof"]=dict(centers=sha_tensor(means),short_ids=ids,full_nn=sha_tensor(full),
                        short_nn=sha_tensor(indices),proto_nn=sha_tensor(chosen),
                        distinct_proto=int(torch.unique(chosen).numel()),
                        repeated_at_shift=int((chosen==chosen.roll(288)).sum().item()))


def subtraction(q,bank,idx,check):
    center=bank.index_select(0,idx)
    matrix,fallback=direction(q,center)
    if check:
        delta=q-bank[idx]
        norms=delta.norm(dim=1)
        assert fallback==int((norms<EPS).sum().item())
        delta=delta/norms.clamp_min(EPS)[:,None]
        delta[norms<EPS]=q[norms<EPS]
        assert torch.equal(matrix,delta@delta.T)
    return matrix.cpu().numpy(),fallback


def pick(f,arm,k=192):
    assert arm in [CHECK,*ARMS] and k==192 and NEIGHBORS==10
    if not hasattr(f,"_r27"):
        f._r27=original(f,k)
        f._r27["audit"]=arm==CHECK
    s=f._r27
    if s["common"]["branch"]=="H":
        return s["order"],dict(s["common"])
    check=s["audit"]
    if "proof" not in s:geometry(f,s,check)
    record=dict(s["common"],**s["proof"])
    if arm==CHECK:
        return s["order"],dict(record,residual_sha=row_signature(f.residual))
    if arm=="r27_zero":
        order,info=tracks.select(LOW,k,f.gram,f.maps[0],residual_distance=False,residual_cover=False)
        assert info["action"]==LOW
        return order,dict(record,residual_sha=None,source="off")
    if arm=="r27_small10":
        a=_residual_gram(f.query,s["small"],s["indices"]).cpu().numpy()
        fallback=None
    else:
        bank,idx={"r27_full1":(f.normal,s["full"][:,0]),
                  "r27_small1":(s["small"],s["indices"][:,0]),
                  "r27_mean":(s["proto"],s["chosen"]),
                  "r27_shift":(s["proto"],s["chosen"].roll(288))}[arm]
        a,fallback=subtraction(f.query,bank,idx,check)
    order,meta=native.select(LOW,FULL_GRID,k,f.gram,f.maps[0],a,trace=False)
    assert meta["action"]==LOW and meta["steps"]==k
    return order,dict(record,residual_sha=row_signature(a),source=arm,fallback=fallback)


def audit(root,f):
    from low_verify import audit as check
    return check(root,f)
