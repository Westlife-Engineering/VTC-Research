"""R26. Assign the *unchanged* merger histogram using a different ordering on the high branch."""
from __future__ import annotations
import numpy as np
import live_cuts as live
import joint
from route_arms import greedy,row_signature

PARENTS={"a":"c18_p_a","j":"c18_p_j"}
SPECS={"r26_"+source+"_"+rule:(source,rule) for source in ("identity","z","shift") for rule in PARENTS}
CONTROLS=[a for a,(mode,_) in SPECS.items() if mode=="identity"]
ARMS=[a for a in SPECS if a not in CONTROLS]


def needs(arm):
    assert arm in SPECS
    return live.needs(PARENTS["j"])


def descending(x):
    if x.shape!=(576,) or not np.isfinite(x).all():
        raise ValueError("require one finite grid")
    return np.argsort(-x,kind="stable")


def transfer(a,z,mode):
    if a.dtype!=np.float32 or mode not in ("identity","z","shift"):
        raise ValueError("bad transfer")
    original=descending(a)
    aligned={"identity":a,"z":z,"shift":np.roll(z,288)}[mode]
    rank=descending(aligned)
    out=np.empty_like(a)
    out[rank]=a[original]
    assert np.array_equal(out[rank],a[original])
    return out,rank


def choose(x,g,rule,k):
    if rule=="a":
        return descending(x)[:k]
    assert rule=="j"
    return joint.select(x,g,k,"joint")[0]


def prepare(f,k):
    maps=f.maps
    fit,_=live._fit(f.bank,live.NO_MEAN)
    branch,_,signals=live.classify(PARENTS["j"],maps,fit,k)
    gram=f.gram
    a=maps[0]
    witness=dict(merger_sha=row_signature(a),gram_sha=row_signature(gram),maps_sha=row_signature(maps),
                 gate_arm=live.NO_MEAN,branch=branch,signals=signals)
    if branch=="L":
        order,meta=greedy(f,live.bg.old.LOW_FIXED,k)
        assert meta["steps"]==k
        return order,{**witness,**meta},None
    assert branch=="H"
    z=live.bg.old.standardize(np.asarray(maps[None],np.float64),fit["layers"]).mean(1)[0]
    orders={rule:choose(a,gram,rule,k) for rule in PARENTS}
    witness.update(z_sha=row_signature(z),z_peaks=descending(z)[:2].tolist(),a_peaks=descending(a)[:2].tolist(),
                   control={rule:row_signature(v) for rule,v in orders.items()},
                   histogram=row_signature(np.sort(a)),tied_a=576-len(np.unique(a)),tied_z=576-len(np.unique(z)))
    return None,witness,z


def pick(f,arm,k=192):
    mode,rule=SPECS[arm]
    assert k==192
    if not hasattr(f,"_transfer26"):
        f._transfer26=prepare(f,k)
    low,witness,z=f._transfer26
    if low is not None:
        return low,dict(witness)
    a=f.maps[0]
    x,rank=transfer(a,z,mode)
    order=choose(x,f.gram,rule,k)
    if mode=="identity":
        assert np.array_equal(x,a) and row_signature(order)==witness["control"][rule]
    assert row_signature(np.sort(x))==witness["histogram"]
    return order,dict(witness,action=arm,steps=k if rule=="j" else 0,x=None,
                      assigned_sha=row_signature(x),target_peaks=rank[:2].tolist(),
                      actual_peaks=descending(x)[:2].tolist(),moved=int(np.count_nonzero(x!=a)))


def audit(root,f):
    from high_verify import audit as check
    return check(root,f)
