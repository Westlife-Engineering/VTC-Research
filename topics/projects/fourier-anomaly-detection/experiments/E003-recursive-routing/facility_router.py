"""R67. Online decision replay and matched set diagnostics without a risk cutoff."""
from __future__ import annotations
import numpy as np

import facility as core
from route_arms import row_signature

MODES={"r67_"+m:m for m in core.ARMS}
ARMS=list(MODES)
CHECK="r67_oracle"
ALL=ARMS+[CHECK]
FORWARD="r67_forward_a"
FROZEN="r67_frozen_forward_a"
REVERSE="r67_reverse_all_a"
METRICS=("end_a","end_raw","first_a","first_rank","selected_a","zeros","max_uncovered","all_strictly_better",
         "own_different","cap_strict","cap_equal","overlap_forward","overlap_reverse")


def needs(arm):
    if arm not in ALL:raise KeyError(arm)
    return (),("merger",)


def distance(gram):
    assert gram.shape==(576,576) and gram.dtype==np.float32 and np.isfinite(gram).all()
    d=np.float32(1)-np.clip(gram,-1.,1.)
    np.fill_diagonal(d,0.)
    return d


def certify(a,d,order,t):
    """All 576 demands. Independently accumulate additions, undoing deletions backwards."""
    assert a.shape==(576,) and a.dtype==np.float32 and d.shape==(576,576)
    assert order.shape==(192,) and order.dtype==np.int64 and len(set(order))==192
    reverse=t["arm"].startswith("reverse_")
    cap=a if t["arm"].endswith("_a") else np.full_like(a,2.)
    seq=np.array(t["steps"],np.int64)
    assert len(seq)==(384 if reverse else 192) and len(set(seq))==len(seq)
    assert seq.min()>=0 and seq.max()<576
    cols=d.T
    best=cols[order].min(0)
    values=np.minimum(a,best)
    if reverse:
        assert np.array_equal(order,np.setdiff1d(np.arange(576),seq))
        start=np.minimum(best,cap)
        trajectory=np.vstack((start,cols[seq[::-1]]))
    else:
        assert np.array_equal(order,seq)
        trajectory=np.vstack((cap,cols[seq]))
    np.minimum.accumulate(trajectory,axis=0,out=trajectory)
    phi=trajectory.sum(axis=1,dtype=np.float64)
    cost=-np.diff(phi)
    if reverse:
        # The newly removed row's own loss before including earlier deleted demands.
        own=trajectory[np.arange(384),seq[::-1]][::-1]
        assert np.all(own<=cost[::-1])
        if "_own_" in t["arm"]:assert np.array_equal(own,t["scores"])
        phi=phi[::-1];cost=cost[::-1]
    else:
        assert np.array_equal(trajectory[-1],np.minimum(best,cap))
        assert np.all(np.diff(t["scores"])<=0)
        if t["arm"].startswith("frozen"):
            g=np.maximum(0.,a[None,:]-cols).sum(axis=1,dtype=np.float64)
            assert np.array_equal(seq,np.argsort(-g,kind="stable")[:192])
            assert np.array_equal(g[seq],t["scores"])
            assert np.all(g[seq]>=cost)
    assert np.array_equal(cost,t["costs"]) and np.all(cost>=0)
    assert phi[0]==t["phi_initial"] and phi[-1]==t["phi_final"]
    if t["arm"].startswith(("reverse_all","forward")):
        assert np.array_equal(cost,t["scores"])
    keep=np.ones(576,bool);keep[order]=False
    assert int(np.count_nonzero(a[keep]<best[keep]))==t["cap_strict"]
    assert int(np.count_nonzero(a[keep]==best[keep]))==t["cap_equal"]
    first=int(seq[0])
    return dict(end_a=float(values.sum(dtype=np.float64)),end_raw=float(best.sum(dtype=np.float64)),
                first_a=float(a[first]),first_rank=1+int((a>a[first]).sum()),selected_a=float(a[order].sum(dtype=np.float64)),
                zeros=int((cost==0).sum()),max_uncovered=float(values.max()),
                all_strictly_better=t["own_strict_disagreements"] or 0,own_different=t["own_disagreements"] or 0,
                cap_strict=t["cap_strict"],cap_equal=t["cap_equal"])


def compute(a,gram,oracle=False):
    d=distance(gram)
    parts={}
    for arm,mode in MODES.items():
        order,trace=core.select(a,gram,mode)
        v=certify(a,d,order,trace)
        if oracle:
            from test_facility import oracle as independent
            expected,cert=independent(a,gram,mode,192)
            assert np.array_equal(order,expected) and trace==cert
        parts[arm]=order,trace,v
    for arm,(order,t,v) in parts.items():
        v["overlap_forward"]=np.intersect1d(order,parts[FORWARD][0]).size
        v["overlap_reverse"]=np.intersect1d(order,parts[REVERSE][0]).size
        assert tuple(v)==METRICS
    assert parts[FORWARD][0][0]==parts[FROZEN][0][0]
    return parts


def pick(f,arm,k=192):
    needs(arm)
    if k!=192:raise ValueError("R67 budget")
    if not hasattr(f,"_r67"):
        a=f.a.cpu().numpy()
        gram=f.gram
        f._r67=(f.p,f.bank,f.p.query,row_signature(a),row_signature(gram),compute(a,gram))
    p,bank,q,asig,gsig,parts=f._r67
    assert p is f.p and bank is f.bank and q is f.p.query
    if arm==CHECK:
        from test_facility import oracle
        a=f.a.cpu().numpy()
        for name,(idx,trace,_) in parts.items():
            exp,cert=oracle(a,f.gram,MODES[name],k)
            assert np.array_equal(idx,exp) and trace==cert
    source=FORWARD if arm==CHECK else arm
    order,t,v=parts[source]
    return order.copy(),dict(action=arm,branch="single",x=None,steps=len(t["steps"]),
                             maps_sha=asig,gram_sha=gsig,facility=t,metrics=v)


def audit(root,frozen):
    from facility_verify import audit as full
    return full(root,frozen)
