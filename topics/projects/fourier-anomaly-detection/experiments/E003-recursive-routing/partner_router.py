"""U31. Keep the U20 device suffix live, recheck only cells with a possible partner."""
from __future__ import annotations

import numpy as np
import torch

import partner_bound as math_gate
import two_cell_router as u
from frontend import Product, FULL_GRID, TAP, _patches, normalize, native
from route_arms import row_signature

ARMS=["u31_device"]
PARENT=u.PARENT
pr=u.pr
assert (u.T,u.ERR,u.GAP,pr.CAP,pr.bg.old.MAD_TO_SD)==(
    math_gate.T,math_gate.ERR,math_gate.GAP,8,math_gate.MAD_TO_SD)


def needs(arm):
    if arm not in ARMS:raise KeyError(arm)
    return u.needs("u20_device")


def tighten(low,high,cells,pre,sparse,fit):
    assert low.dtype==high.dtype==np.float64 and low.shape==high.shape==(4,576)
    assert cells.ndim==1 and len(cells)>0 and np.all((0<=cells)&(cells<576))
    assert pre.shape==sparse.shape==(3,4*len(cells))
    assert pre.dtype==sparse.dtype==np.float32 and np.isfinite(pre).all()
    assert np.isfinite(sparse).all() and np.max(np.abs(sparse))<=1+u.ERR
    ceiling=high[1:,cells].copy()
    for dst,sign in ((low,1),(high,-1)):
        sim=np.maximum(pre,sparse.astype(float)+sign*u.ERR)
        dist=np.float32(1)-np.clip(sim,-1,1).astype(np.float32)
        dst[1:,cells]=dist.reshape(3,len(cells),4).max(2)
    assert np.all(low<=high) and np.all(high[1:,cells]<=ceiling)
    return u.bound(low,fit),u.bound(high,fit)


def survivors(high,first,fit):
    assert high.shape==(4,576) and high.dtype==np.float64
    z=pr.bg.old.standardize(high[None],fit["layers"]).mean(1)[0]
    mad=tuple(float(np.asarray(x).item()) for x in fit["mad"])
    keep=math_gate.partners(z,mad)
    return keep[(keep!=first[0])&(keep!=first[1])]


def suffix(queries,best,cells,held):
    assert len(cells)>0 and set(held)==set(pr._POST)
    ids=(4*cells[:,None]+np.arange(4)).reshape(-1)
    ix=torch.as_tensor(ids,device=queries[0].device,dtype=torch.long)
    pre=torch.stack([v.index_select(0,ix) for v in best])
    exact=torch.stack([u.gpu_search(q.index_select(0,ix),held[name])
                       for q,name in zip(queries,pr._POST,strict=True)])
    return tuple(torch.stack((pre,exact)).cpu().numpy())


def route(f,fit,k,inspect):
    a=f.a
    raw=[_patches(f.p.blocks[t],576,f.device,f.p.inverse) for t in TAP]
    queries=[normalize(x) for x in raw]
    best=[pr._maxima(q,f.upload(key)) for q,key in zip(queries,pr._PRE,strict=True)]
    partial=pr._maps(a,best)
    upper=u.bound(partial,fit)
    signal=dict(upper=upper)
    held={}
    first=np.empty(0,dtype=np.int64)
    second=first
    sparse=partner_sparse=full=None
    decision="L" if upper<u.T-u.GAP else "?"
    scope="prefix"
    if decision=="?":
        first=u.nominate(partial,fit)
        pre,sparse,sent=u.sparse_search(f,"u20_device",raw,queries,best,first,held)
        assert sent==0
        low=np.zeros_like(partial,dtype=float)
        low[0]=partial[0]
        high=partial.astype(float)
        l,h=tighten(low,high,first,pre,sparse,fit)
        assert h<=upper+u.GAP
        decision=u.decision(l,h)
        signal.update(lower=l,tighter=h)
        scope="pair"
        if decision=="?":
            second=survivors(high,first,fit)
            if len(second):
                pre,partner_sparse=suffix(queries,best,second,held)
                left,right=tighten(low,high,second,pre,partner_sparse,fit)
                assert l<=left+u.GAP and right<=h+u.GAP
                l,h=left,right
                decision=u.decision(l,h)
                signal.update(second_lower=l,second_upper=h)
                scope="partners"
        if decision=="?":
            for i,(q,key) in enumerate(zip(queries,pr._POST,strict=True)):
                best[i]=torch.maximum(best[i],u.gpu_search(q,held.pop(key)))
            full=pr._maps(a,best)
            decision,_,actual=u.live.classify(PARENT,full,fit,k)
            risk=actual["gate_value"]
            assert l<=risk+u.GAP and risk<=h+u.GAP
            signal.update(actual)
            scope="full"
    held.clear()
    assert decision in ("L","H")
    if decision=="H":
        f._sim_parts=None
        action=pr.bg.old.UP_BASE
        residual=None
    else:
        action=pr.bg.old.LOW_FIXED
        residual=f.residual
    order,info=native.select(action,FULL_GRID,k,f.gram,partial[0],residual,trace=False)
    checked=len(first)+len(second)
    assert checked<=576
    units=pr.CAP*576+(f.bank.n-pr.CAP)*(checked+576*int(scope=="full"))
    info.update(dual=False,branch=decision,residual_used=residual is not None,local_used=False,
                signals=signal,signal_scope=scope,early_exit=scope!="full",host_query_bytes=0,
                checked_cells=first.tolist(),partner_cells=second.tolist(),pair_count=units*3*4*2304)
    if inspect:
        info.update(prefix_maps_sha=row_signature(partial),merger_sha=row_signature(partial[0]),
                    maps_sha=None if full is None else row_signature(full),
                    sparse=None if sparse is None else sparse.tolist(),
                    partner_sparse=None if partner_sparse is None else partner_sparse.tolist())
    return order,info


class _Host(u._Host):
    def __init__(self,product,arm,*,entry=None):
        needs(arm)
        super().__init__(product,"u20_device",entry=entry)
        self.arm=arm
        self.metadata.update(mode=arm)

    def pick(self,p,k=192,*,inspect=False):
        assert p.shape==FULL_GRID and k==192
        f=self.fields(p,self)
        order,info=route(f,self.fit,k,inspect)
        post=sum(self.metadata["tensors"][key] for key in pr._POST)
        loading=info["signal_scope"]!="prefix"
        assert f.loaded=={"merger",*pr._PRE,*(pr._POST if loading else [])}
        assert f._sim_parts is None and f._local is None
        assert info["residual_used"]==("nn" in f.saved)==(f._residual is not None)
        assert f.transferred==self.metadata["tensor_bytes"]-post*int(not loading)
        info.update(bank_signature=self.signature,bank_bytes=f.transferred,
                    host_scan_min=0,saved_bytes=post*int(not loading),
                    prefix_n=pr.CAP,suffix_n=self.n-pr.CAP,suffix_uploaded=loading,
                    fallback=not info["early_exit"])
        return order,info


def bind(shared,arm):
    h=_Host(shared,arm)
    assert h.metadata["pinned"]
    return h


def preload(name,arm,*,pin=True):
    h=_Host(Product(name,needs(arm)[1],pin=pin),arm)
    assert not pin or h.metadata["pinned"]
    return h


def pick(f,arm,k=192):
    needs(arm)
    if not hasattr(f.bank,"_u31_host"):
        f.bank._u31_host=_Host(f.bank,arm)
    return f.bank._u31_host.pick(f.p,k,inspect=True)


def audit(root,frozen):
    from partner_verify import audit as check
    return check(root,frozen)
