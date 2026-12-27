"""D130. Exact normal-calibration order statistics at two fixed short quotas."""
from __future__ import annotations

import numpy as np


def _branch(a, b, ids, t, k, s, up):
    """For each strict count s, maximize ties after switching exactly floor(n/2) rows."""
    above_a, above_b = a > t, b > t
    eq_a, eq_b = a == t, b == t
    strict_gain = above_b.astype(np.int8) - above_a
    tie_gain = eq_b.astype(np.int8) - eq_a
    # Once s and the number of new strict alarms are fixed, all three
    # class quotas are determined. Valid cells necessarily have 0 <= up <= s.
    down = int(above_a.sum()) + up - s
    same = len(ids)//2 - down - up
    valid = up <= s
    total = np.full(valid.shape, int(eq_a.sum()), dtype=np.int64)
    classes = []
    for change, take in ((-1, down), (0, same), (1, up)):
        group = np.flatnonzero(strict_gain == change)
        order = group[np.argsort(-tie_gain[group], kind="stable")]
        prefix = np.r_[0, np.cumsum(tie_gain[order], dtype=np.int64)]
        valid &= (take >= 0) & (take <= len(order))
        total += prefix[np.clip(take, 0, len(order))]
        classes.append(ids[order])
    total[~valid] = -1
    best_up = total.argmax(axis=1)
    return total[np.arange(k+1), best_up], best_up, int(above_a.sum()), classes


def _indices(state, strict, q):
    _, up, base, (down_ids, same_ids, up_ids) = state
    u = int(up[strict])
    d = base + u - strict
    return np.concatenate((down_ids[:d], same_ids[:q-d-u], up_ids[:u]))


def cuts(long, short, high) -> dict[float, tuple[int, ...]]:
    """Return all attainable product cutoffs and one sorted original-index witness each."""
    if not all(isinstance(v, np.ndarray) and not np.ma.isMaskedArray(v)
               and v.ndim == 1 and v.shape == long.shape for v in (long,short,high)):
        raise ValueError("expected three unmasked vectors of identical length")
    if (not len(long) or high.dtype != np.bool_ or
            any(v.dtype.kind != "f" or v.dtype.itemsize > 8 or not np.isfinite(v).all()
                for v in (long,short))):
        raise ValueError("finite nonempty floating scores up to float64 and a boolean gate required")
    a, b = np.asarray(long, np.float64), np.asarray(short, np.float64)
    high = np.asarray(high)
    k = len(a)//20
    rank = len(a)-1-k
    lower = np.partition(np.minimum(a,b), rank)[rank]
    upper = np.partition(np.maximum(a,b), rank)[rank]
    values = np.unique(np.concatenate((a,b)))
    sides = [np.flatnonzero(mask) for mask in (~high, high)]
    grouped = [(a[idx], b[idx], idx) for idx in sides]
    quotas = tuple(len(idx)//2 for idx in sides)
    s = np.arange(k+1)[:, None]
    u = s.T
    strict = s + u
    result = {}
    for t in values[(values >= lower) & (values <= upper)]:
        left, right = (_branch(x,y,idx,t,k,s,u) for x,y,idx in grouped)
        e_l, e_h = left[0][:,None], right[0][None,:]
        feasible = ((e_l >= 0) & (e_h >= 0) & (strict <= k) &
                    (strict + e_l + e_h > k))
        if not feasible.any():
            continue
        i, j = map(int, np.unravel_index(feasible.argmax(), feasible.shape))
        keep = np.zeros(len(a), bool)
        keep[_indices(left,i,quotas[0])] = True
        keep[_indices(right,j,quotas[1])] = True
        actual = np.where(keep,b,a)
        if (tuple(int(keep[idx].sum()) for idx in sides) != quotas
                or np.count_nonzero(actual > t) != i+j
                or np.count_nonzero(actual == t) != left[0][i]+right[0][j]
                or np.partition(actual,rank)[rank] != t):
            raise ArithmeticError("invalid short-quota threshold certificate")
        result[float(t)] = tuple(np.flatnonzero(keep).tolist())
    if not result:
        raise ArithmeticError("fixed quotas must admit at least one allocation")
    return result
