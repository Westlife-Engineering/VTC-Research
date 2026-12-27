"""D96. Only the middle of a support-defined risk order may use a second observation."""
from __future__ import annotations

import numpy as np


def vector(x):
    z = np.asarray(x, dtype=np.float64)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("expected a finite nonempty score vector")
    return z


def bounds(support):
    """Use ceil(.90 n) and the maximum. Keep ties intact, including an empty band."""
    x = np.sort(vector(support))
    return float(x[len(x)-len(x)//10-1]), float(x[-1])


def segments(x, edges):
    lo, hi = edges
    if not np.isfinite([lo,hi]).all() or lo > hi:
        raise ValueError("invalid band limits")
    x = vector(x)
    return (x > lo).astype(np.int8)+(x > hi)


def keys(x, z, edges):
    x, z = vector(x), vector(z)
    if x.shape != z.shape:
        raise ValueError("one second observation per first score")
    segment = segments(x,edges)
    return segment, np.where(segment == 1, z, x)


def fit(cal, weights):
    """Each weight row is one group resample. Tied keys never straddle an alarm."""
    flag,v = cal
    if (flag.shape != v.shape or weights.ndim != 2 or weights.shape[1] != len(v)
            or weights.dtype.kind not in "ui" or (weights<0).any()):
        raise ValueError("invalid calibration multiplicities")
    order = np.lexsort((v, flag))
    total = weights[:,order].cumsum(1, dtype=np.int64)
    n = total[:,-1]
    if (n==0).any():
        raise ValueError("empty calibration resample")
    k = n-n//20
    index = order[(total >= k[:,None]).argmax(1)]
    return flag[index], v[index]


def alarm(query, cutoff):
    s, v = query
    c, t = cutoff
    return (s > c[:,None]) | ((s == c[:,None]) & (v > t[:,None]))


def decide(x, edges, bucket, value, secondary):
    """An observable lazy binary rule. Never call the second stage outside its decision set."""
    x = vector(x)
    s = segments(x,edges)
    if bucket not in (0,1,2) or not np.isfinite(value):
        raise ValueError("invalid cutoff")
    use = (s == 1) & (bucket == 1)
    yes = (s > bucket) | ((s == bucket) & (x > value))
    if use.any():
        late = vector(secondary(np.flatnonzero(use)))
        if len(late) != int(use.sum()):
            raise ValueError("missing second observation")
        yes[use] = late > value
    return yes, use


def ranks(query):
    """AUC only. Return the exact tied order of query keys without floating offsets."""
    s,v = query
    j = np.lexsort((v,s))
    change = (s[j][1:]!=s[j][:-1]) | (v[j][1:]!=v[j][:-1])
    out = np.zeros(len(j),dtype=int)
    out[j] = np.cumsum(np.r_[False,change])
    return out


def shuffled(binary, use, group):
    """Exact expected alarms after permuting same-size groups of reviewed images.

    Group all reviewed slots of an object. Exchange equal numbers of such slots,
    then randomly assign within the receiving group. Keep the unreviewed slots fixed.
    The calibration order statistic is invariant to permutation within its own band.
    """
    if binary.dtype != bool or use.dtype != bool or binary.shape != use.shape or len(group) != len(use):
        raise ValueError("invalid shuffle inputs")
    probability = binary.astype(float)
    idx = np.flatnonzero(use)
    _, inverse, number = np.unique(np.asarray(group)[idx],return_inverse=True,return_counts=True)
    scope = number[inverse]
    for size in np.unique(scope):
        active = idx[scope==size]
        probability[active] = binary[active].mean()
    assert np.isclose(probability.sum(),binary.sum())
    return probability
