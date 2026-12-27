"""R23 offline-only interventions. Only coordinates cross a paired image boundary."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from control import R,get,digest
from runio import sha_tensor
from study import path_for
from swap_plan import CONTROL,SWAP,ROTATE,BIN,RANDOM,ARMS,PARENT

ALL=[CONTROL,*ARMS]


def needs(arm):
    assert arm in ALL
    return (),("merger",) if arm==BIN else ()


@lru_cache(maxsize=1)
def assignment():
    src=path_for("D23","out/assignment.json")
    stored=get(src)
    assert digest(stored)==get(path_for("D23","out/summary.json"))["assignment"]
    return stored


def bands(a):
    assert a.shape==(576,) and a.dtype==np.float32 and np.isfinite(a).all()
    return np.argsort(a,kind="stable").reshape(24,24)


def permuted(arm,image,order,a):
    assert arm in (BIN,RANDOM)
    rng=np.random.default_rng(int(digest([42,arm,image]),16))
    if arm==RANDOM:
        indices=rng.permutation(576)
    else:
        groups=bands(a)
        indices=np.empty(576,dtype=np.int64)
        for g in groups:
            indices[g]=rng.permutation(g)
        assert np.array_equal(np.argsort(groups.ravel())[indices]//24,np.argsort(groups.ravel())//24)
    assert np.array_equal(np.sort(indices),np.arange(576))
    return indices[order]


def select(arm,image,table,a=None):
    assert arm in ALL and len(image)==64
    current=table[image]
    origin=np.asarray(current["order"],dtype=np.int64)
    assert origin.shape==(192,)
    donor=current["donor"] if arm==SWAP else image
    assert table[donor]["branch"]==current["branch"]
    if arm in (CONTROL,SWAP):
        order=np.array(table[donor]["order"],dtype=np.int64)
    elif arm==ROTATE:
        order=575-origin
    else:
        order=permuted(arm,image,origin,a)
    assert order.shape==(192,) and len(np.unique(order))==192 and order.min()>=0 and order.max()<576
    hit=int(np.intersect1d(order,origin,assume_unique=True).size)
    return order,dict(action=arm,branch=current["branch"],parent_arm=PARENT,source_visual=donor,
                      shared=hit,x=None,steps=0,offline_only=True)


def pick(field,arm,k):
    assert k==192
    if not hasattr(field,"_r23_identity"):
        field._r23_identity=sha_tensor(field.p.query)
    return select(arm,field._r23_identity,assignment(),field.a.cpu().numpy() if arm==BIN else None)


def audit(root,frozen):
    from swap_verify import audit as check
    return check(root,frozen)
