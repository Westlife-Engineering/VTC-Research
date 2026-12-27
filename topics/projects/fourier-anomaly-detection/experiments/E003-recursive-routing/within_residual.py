"""R55. Is conditioning a residual on similar cells from the query itself sufficient?"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch

from bank.router import EPS,NEIGHBORS
from centered_router import PARENT,LOW,_common,_lf
import live_cuts as lc
from route_arms import row_signature

N=576
WIDTH=24
K=10
OFFSET=N//2
CHECK=["r55_identity","r55_one"]
ARMS=["r55_query10","r55_query1","r55_grid10","r55_query_shift","r55_normal_shift"]
ALL=CHECK+ARMS
SPECS=dict(zip(ALL,[("normal",10,False),("normal",1,False),
                    ("query",10,False),("query",1,False),("grid",10,False),
                    ("query",10,True),("normal",10,True)],strict=True))
assert NEIGHBORS==K


def needs(arm):
    if arm not in SPECS:raise KeyError(arm)
    return lc.needs(PARENT)


def closest(gram):
    if gram.ndim!=2 or gram.shape[0]!=gram.shape[1] or len(gram)<=K or gram.dtype!=np.float32:
        raise ValueError("use an FP32 similarity matrix with enough rows")
    if not np.isfinite(gram).all():raise ValueError("invalid similarity")
    d=1.-np.clip(gram,-1.,1.)
    np.fill_diagonal(d,np.inf)
    order=np.argsort(d,axis=1,kind="stable")[:,:K+1]
    selected=np.take_along_axis(d,order,1)
    ties={w:int(np.count_nonzero(selected[:,w-1]==selected[:,w])) for w in (1,K)}
    return order[:,:K].copy(),ties


@lru_cache(maxsize=1)
def spatial():
    y,x=np.divmod(np.arange(N),WIDTH)
    d=np.square(y[:,None]-y)+np.square(x[:,None]-x)
    np.fill_diagonal(d,2*N+1)
    order=np.argsort(d,axis=1,kind="stable")[:,:K+1]
    ordered=np.take_along_axis(d,order,1)
    return order[:,:K].copy(),{K:int(np.count_nonzero(ordered[:,K-1]==ordered[:,K]))}


def check_order(gram,idx,space):
    # Independent lexicographic check on every grid row of the two small stages.
    cells=np.arange(N)
    y,x=np.divmod(cells,WIDTH)
    for j,selected in enumerate(idx):
        others=cells[cells!=j]
        if space=="grid":
            distances=np.square(y[others]-y[j])+np.square(x[others]-x[j])
        else:
            distances=np.subtract(np.float32(1.),np.clip(gram[j,others],-1.,1.),dtype=np.float32)
        expected=others[np.lexsort((others,distances))[:K]]
        assert np.array_equal(expected,selected)


def centered(query,bank,idx,*,audit=False):
    if query.ndim!=2 or query.shape[1]!=bank.shape[1] or idx.ndim!=2 or idx.shape[0]!=len(query):
        raise ValueError("incompatible neighbors")
    if query.dtype!=bank.dtype or query.dtype!=torch.float32 or idx.dtype!=torch.int64 or idx.shape[1] not in (1,K):
        raise ValueError("invalid center inputs")
    center=torch.zeros_like(query)
    for j in range(idx.shape[1]):
        center.add_(bank.index_select(0,idx[:,j]))
    center=center/idx.shape[1]
    delta=query-center
    norm=torch.linalg.vector_norm(delta,dim=1,keepdim=True)
    direction=torch.where(norm<EPS,query,delta/norm.clamp_min(EPS))
    matrix=direction@direction.T
    fallback=int((norm<EPS).sum().item())
    if audit:
        raw=bank[idx].unbind(1)
        alternate=raw[0].clone()
        for other in raw[1:]:alternate=alternate+other
        assert torch.equal(alternate/len(raw),center)
        gap=query-alternate/len(raw)
        lengths=gap.norm(dim=1)
        normalized=gap/lengths.clamp_min(EPS)[:,None]
        normalized[lengths<EPS]=query[lengths<EPS]
        assert fallback==int((lengths<EPS).sum().item()) and torch.equal(normalized@normalized.T,matrix)
        assert torch.isfinite(matrix).all()
    return matrix.cpu().numpy(),fallback


def choices(f,state,source):
    attr="neighbors_"+source
    if attr not in state:
        if source=="normal":
            idx=f.indices
            assert tuple(idx.shape)==(N,K)
            pair=idx.cpu().numpy(),{}
        elif source=="query":
            pair=closest(f.gram)
        elif source=="grid":
            pair=spatial()
        else:raise KeyError(source)
        idx=pair[0]
        assert not (np.diff(np.sort(idx,axis=1),axis=1)==0).any()
        assert 0<=idx.min()<=idx.max()<(len(f.normal) if source=="normal" else N)
        if source!="normal":
            assert not (np.arange(N)[:,None]==idx).any()
            if state["check"]:check_order(f.gram,idx,source)
        state[attr]=pair
    return state[attr]


def relation(raw,idx,own):
    n,k=idx.shape
    assert raw.shape==idx.shape and n==N and k in (1,K)
    match=(raw[:,:,None]==idx[:,None,:]).any(2).sum()
    a=dict(neighbors=k,unique=int(np.unique(idx).size),base_neighbors_sha=row_signature(raw),
           neighbors_sha=row_signature(idx),overlap=int(match))
    if own:
        point=np.arange(N)
        selfhits=int(np.count_nonzero(point[:,None]==idx))
        first=idx[:,0]
        dy=np.abs(point[:,None]//WIDTH-idx//WIDTH)
        dx=np.abs(point[:,None]%WIDTH-idx%WIDTH)
        mutual=int(np.count_nonzero((first[first]==point)&(first!=point)))
        a.update(self_count=selfhits,mutual=mutual,manhattan=int((dx+dy).sum()))
    return a


@torch.no_grad()
def pick(f,arm,k=192):
    needs(arm)
    assert k==192
    if not hasattr(f,"_r55"):
        f._r55=_common(f,k,arm==CHECK[0])
    state=f._r55
    assert arm not in CHECK or state["check"]
    info=dict(state["info"])
    if "high" in state:
        return state["high"],info
    source,width,shift=SPECS[arm]
    base,ties=choices(f,state,source)
    raw=base[:,:width].copy()
    idx=np.roll(raw,OFFSET,axis=0) if shift else raw
    if shift:
        assert np.array_equal(np.roll(idx,-OFFSET,axis=0),raw)
        assert np.array_equal(np.bincount(raw.ravel()),np.bincount(idx.ravel()))
    bank=f.normal if source=="normal" else f.query
    matrix,fallback=centered(f.query,bank,torch.as_tensor(idx,device=bank.device),audit=state["check"])
    if arm==CHECK[0]:assert np.array_equal(matrix,f.residual)
    order=_lf(f,k,matrix)
    return order,dict(info,source=source,shift=shift,residual_sha=row_signature(matrix),
                      boundary_ties=ties.get(width),fallback=fallback,**relation(raw,idx,source!="normal"))


def audit(root,frozen):
    from within_verify import audit as verify
    return verify(root,frozen)
