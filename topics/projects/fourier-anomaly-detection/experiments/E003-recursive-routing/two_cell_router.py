"""U20 direct two-cell queries with measured host, transfer and fallback paths."""
from __future__ import annotations

import numpy as np
import torch
import prefix_router as pr
import live_cuts as live
import two_cell_host as host
from frontend import Product, TAP, FULL_GRID, _patches, normalize, native
from route_arms import row_signature

ARMS=["u20_prefix","u20_device","u20_host"]
ERR=2.**-11
T=pr.THRESHOLD
GAP=pr.GAP
PARENT=live.NO_MEAN


def needs(arm):
    if arm not in ARMS:
        raise KeyError(arm)
    return live.needs(PARENT)


def bound(field,fit):
    return live.classify(PARENT,field,fit)[2]["gate_value"]


def nominate(field,fit):
    z=pr.bg.old.standardize(field[None].astype(float),fit["layers"]).mean(1)[0]
    assert np.isfinite(z).all() and z.shape==(576,)
    return np.argsort(-z,kind="stable")[:2]


def interval(partial,cells,pre,sparse,fit):
    """Physical maximum for the omitted portion can differ from its large GEMM."""
    assert pre.shape==sparse.shape==(3,8)
    assert pre.dtype==sparse.dtype==np.float32
    assert np.isfinite(pre).all() and np.isfinite(sparse).all()
    assert np.max(np.abs(sparse))<=1+ERR
    lower=np.zeros_like(partial,dtype=float)
    upper=partial.astype(float)
    lower[0]=partial[0]
    for dst,sign in ((lower,1),(upper,-1)):
        # Bound the final FP32 patch distance, with exact prefix where it wins.
        merged=np.maximum(pre,sparse.astype(float)+sign*ERR)
        dist=np.float32(1.)-np.clip(merged,-1.,1.).astype(np.float32)
        dst[1:,cells]=dist.reshape(3,2,4).max(2)
    assert (lower<=upper).all() and (upper<=partial).all()
    left=bound(lower,fit)
    right=bound(upper,fit)
    assert left<=right+GAP
    return left,right


def decision(left,right):
    assert np.isfinite([left,right]).all() and left<=right+GAP
    return "L" if right<T-GAP else "H" if left>T+GAP else "?"


def gpu_search(q,unit):
    assert len(unit)%pr._BLOCK==0 and q.dtype==unit.dtype==torch.float32
    best=q.new_full((len(q),),-torch.inf)
    for ref in unit.split(pr._BLOCK):
        best=torch.maximum(best,(q@ref.T).amax(1))
    return best


def sparse_search(f,arm,raw,queries,best,cells,held):
    ind=torch.as_tensor((4*cells[:,None]+np.arange(4)).reshape(-1),device=f.device,dtype=torch.long)
    known=torch.stack([v.index_select(0,ind) for v in best])
    if arm=="u20_host":
        short=torch.stack([q.index_select(0,ind) for q in raw]).cpu()
        assert short.shape==(3,8,1280) and short.dtype==torch.bfloat16
        pre=known.cpu().numpy()
        subset=np.stack([host.maxima(q,f.bank.raw[key]) for q,key in zip(short,pr._POST,strict=True)])
        return pre,subset,short.nbytes
    assert arm=="u20_device"
    small=[]
    for q,key in zip(queries,pr._POST,strict=True):
        unit=normalize(f.upload(key))
        held[key]=unit
        small.append(gpu_search(q.index_select(0,ind),unit))
    # All results are tiny. Record the same host-visible inputs for both implementations.
    pair=torch.stack([known,torch.stack(small)]).cpu().numpy()
    return pair[0],pair[1],0


def route(f,arm,fit,k,inspect):
    a=f.a
    raw=[_patches(f.p.blocks[t],576,f.device,f.p.inverse) for t in TAP]
    queries=[normalize(x) for x in raw]
    best=[pr._maxima(q,f.upload(key)) for q,key in zip(queries,pr._PRE,strict=True)]
    partial=pr._maps(a,best)
    upper=bound(partial,fit)
    early=upper<T-GAP
    cells=None; lower=None; tighter=None; sparse=None
    signal={"upper":upper}
    held={}; sent=0; selected="L" if early else "?"
    scope="prefix" if early else "full"
    if not early and arm!="u20_prefix":
        cells=nominate(partial,fit)
        pre,sparse,sent=sparse_search(f,arm,raw,queries,best,cells,held)
        lower,tighter=interval(partial,cells,pre,sparse,fit)
        assert tighter<=upper+GAP
        signal.update(lower=lower,tighter=tighter)
        selected=decision(lower,tighter)
        if selected!="?":
            scope="pair"
    full=None
    if selected=="?":
        # Reuse the entire prefix and, when applicable, already uploaded suffix.
        for i,(q,key) in enumerate(zip(queries,pr._POST,strict=True)):
            post=gpu_search(q,held.pop(key)) if key in held else pr._maxima(q,f.upload(key))
            best[i]=torch.maximum(best[i],post)
        full=pr._maps(a,best)
        selected,_,exact=live.classify(PARENT,full,fit,k)
        signal.update(exact)
        risk=exact["gate_value"]
        assert risk<=upper+GAP
        if lower is not None:
            assert lower<=risk+GAP and risk<=tighter+GAP
    held.clear()
    assert selected in ("L","H")
    if selected=="H":
        f._sim_parts=None
        action=pr.bg.old.UP_BASE
        residual=None
    else:
        action=pr.bg.old.LOW_FIXED
        residual=f.residual
    order,info=native.select(action,FULL_GRID,k,f.gram,partial[0],residual,trace=False)
    info.update(dual=False,branch=selected,residual_used=residual is not None,local_used=False,
                signals=signal,signal_scope=scope,early_exit=scope!="full",host_query_bytes=sent,
                checked_cells=[] if cells is None else cells.tolist())
    if inspect:
        info.update(prefix_maps_sha=row_signature(partial),merger_sha=row_signature(partial[0]),
                    maps_sha=None if full is None else row_signature(full),
                    sparse=None if sparse is None else sparse.tolist())
    return order,info


class _Host:
    def __init__(self,product,arm,*,entry=None):
        needs(arm)
        self.arm=arm
        # The support layout is identical to the original split. Only this gate
        # fit stays live on the deployment object. The old path never runs.
        parts=pr._Host(product,"u09_staged",entry=entry)
        self.raw=parts.raw
        self.n=parts.n
        self.fields=parts.fields
        self.signature=parts.signature
        self.fit,extra=live._fit(product,PARENT)
        self.new_statistic_bytes=parts.new_statistic_bytes+extra
        used=sum(x.nbytes for pair in self.fit.values() for x in pair)
        assert used==parts.metadata["statistic_bytes"]==80
        self.resident_bytes=parts.resident_bytes
        self.metadata=dict(parts.metadata,base=PARENT,mode=arm,guard=ERR,
                           cpu_threads=host.thread_count() if arm=="u20_host" else 0,
                           gate_increment=extra)

    def pick(self,p,k=192,*,inspect=False):
        assert p.shape==FULL_GRID and k==192
        f=self.fields(p,self)
        order,info=route(f,self.arm,self.fit,k,inspect)
        sizes=self.metadata["tensors"]
        post=sum(sizes[k] for k in pr._POST)
        touched=bool(info["checked_cells"])
        cpu=touched and self.arm=="u20_host"
        loading=not info["early_exit"] or (touched and self.arm=="u20_device")
        assert f.loaded=={"merger",*pr._PRE,*(pr._POST if loading else [])}
        assert f._sim_parts is None and f._local is None
        assert info["residual_used"]==("nn" in f.saved)==(f._residual is not None)
        assert info["host_query_bytes"]==61440*int(cpu)
        assert f.transferred==self.metadata["tensor_bytes"]-post*int(not loading)
        info.update(bank_signature=self.signature,bank_bytes=f.transferred,
                    host_scan_min=post*int(cpu),saved_bytes=post*int(not loading),
                    prefix_n=pr.CAP,suffix_n=self.n-pr.CAP,suffix_uploaded=loading,
                    fallback=touched and not info["early_exit"])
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
    if not hasattr(f.bank,"_u20_hosts"):
        f.bank._u20_hosts={}
    cache=f.bank._u20_hosts
    if arm not in cache:
        cache[arm]=_Host(f.bank,arm)
    return cache[arm].pick(f.p,k,inspect=True)


def audit(root,frozen):
    from two_cell_verify import audit as check
    return check(root,frozen)
