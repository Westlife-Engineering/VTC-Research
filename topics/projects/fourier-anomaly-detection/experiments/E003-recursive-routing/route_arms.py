"""Reference arms and the two-by-two greedy experiment. Inputs are label-free."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from bank.policy import (LOW_FIXED,LOW_LINEAR,SIDE,UP_RANK,UP_BASE,policy)
from frontend import (P61,MERGER,AP192,FULL,TAP,FIELDS,TAPS,Fields,native,minimal,
                      FULL_GRID,BANK_METHODS)
from ivt.route import uniform

ACTIONS=(LOW_FIXED,LOW_LINEAR,SIDE,UP_RANK,UP_BASE)
RANKS=("ff","af","fg","ag","mean","shuffle")
STATIC=("A192","uniform")
BASE=(FULL,P61,MERGER,AP192)
CORE=(*BASE,*ACTIONS,*RANKS,*STATIC)
MODES={"ff":"frozen","af":"frozen","fg":"update","ag":"update","shuffle":"update","mean":"mean"}


def needs(arm):
    if arm in BANK_METHODS:
        return tuple(TAPS[arm]),tuple(FIELDS[arm])
    if arm in RANKS or arm=="A192" or arm in ACTIONS:
        return (),("merger","window3") if arm==SIDE else ("merger",)
    if arm in (FULL,"uniform"):
        return (),()
    raise KeyError(arm)


def row_signature(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def greedy(f,action,k):
    a=f.local if action==SIDE else f.a.cpu().numpy()
    residual=None if action in (SIDE,UP_BASE) else f.residual
    return native.select(action,FULL_GRID,k,f.gram,a,residual,trace=False)


def rank_arms(f,arm,k,*,permuted=None):
    a=f.a.cpu().numpy()
    r0=minimal.risk(a,f.bank.dist)
    r=r0 if arm not in ("ff","fg") else minimal.fixed_r(f.bank.dist)
    if arm=="shuffle":
        assert permuted is not None
        r=float(permuted)
    distance=np.float32(1)-np.clip(f.gram,-1,1)
    order=minimal.select(a,distance,r,k,MODES[arm])
    return order,dict(action=arm,branch="single",r=r,original_r=r0,x=None,
                      steps=k if MODES[arm]=="update" else 2)


def pick(f,arm,k=192,*,permuted=None,inspect=False):
    """Return ordered CPU selection or None for all rows. No label/ID is accepted."""
    if arm==FULL:
        return None,dict(action=arm,branch="single",x=None,steps=0)
    assert f.p.shape==FULL_GRID and k in (192,72)
    if arm in (P61,MERGER):
        maps=f.maps if arm==P61 else f.a.cpu().numpy()[None,:]
        branch,action,signals=policy(maps,f.bank.stats[arm],k)
        order,info=greedy(f,action,k)
        info.update(branch=branch,signals=signals)
        if inspect:
            info.update(maps_sha=row_signature(maps))
        return order,info
    if arm in ACTIONS:
        order,info=greedy(f,arm,k)
        info.update(branch="single")
        return order,info
    if arm==AP192:
        a=f.layer(16,template=True)
        scores=a*(.5+.5*f.saved["similarity"])
        order=torch.argsort(scores,descending=True,stable=True)[:k].cpu().numpy()
    elif arm in RANKS:
        return rank_arms(f,arm,k,permuted=permuted)
    elif arm=="A192":
        order=torch.argsort(f.a,descending=True,stable=True)[:k].cpu().numpy()
    elif arm=="uniform":
        order=uniform(24,24,k)
    else:
        raise KeyError(arm)
    return order,dict(branch="single",action=arm,x=None,steps=0)


def canonical(order,p,k):
    if order is None:
        return None
    assert order.shape==(k,) and order.dtype==np.int64 and order.min()>=0 and order.max()<len(p.query)
    idx=np.sort(order)
    assert np.all(np.diff(idx)>0)
    return torch.from_numpy(idx).to(device=p.query.device)


def validate_legacy(f,arm,order,info,k):
    picked,truth=f.bank.legacy_pick(f.p,arm,k=k,trace=True)
    assert picked.tolist()==sorted(order.tolist())
    assert truth["selection_order"]==order.tolist()
    assert all(truth[x]==info[x] for x in ("action","steps","x"))
    if arm in (P61,MERGER):
        for field in ("branch","maps_sha","signals","tracks"):
            assert info[field]==truth[field],(arm,field,truth[field],info[field])


def check_grid(routes):
    if set(("ff","af","fg","ag")) <= set(routes):
        assert len({int(routes[a][0][0]) for a in ("ff","af","fg","ag")})==1
        for a,b in (("ff","fg"),("af","ag")):
            assert np.array_equal(routes[a][0][:2],routes[b][0][:2])
            assert routes[a][1]["r"]==routes[b][1]["r"]
        if routes["ff"][1]["r"]==routes["af"][1]["r"]:
            for a,b in (("ff","af"),("fg","ag")):
                assert np.array_equal(routes[a][0],routes[b][0])
    for arm in (P61,MERGER):
        if arm in routes:
            action=routes[arm][1]["action"]
            if action in routes:
                assert np.array_equal(routes[arm][0],routes[action][0])
