"""R111 offline attribution only. Match donor replacements on a frozen selection."""
from collections.abc import Mapping
import math

import numpy as np


N, WIDTH = 576, 3584


def cost(query, donor):
    """Squared L2 disturbance for each original raster row. No feature normalization."""
    for x in (query, donor):
        if not isinstance(x, np.ndarray) or x.shape != (N, WIDTH) or x.dtype != np.float32:
            raise ValueError("expected float32[576,3584] widened from BF16")
    out = np.empty(N, np.float64)
    for start in range(0, N, 32):
        sl = slice(start, start+32)
        a, b = query[sl], donor[sl]
        if np.any((a.view(np.uint32) | b.view(np.uint32)) & np.uint32(0xffff)):
            raise ValueError("features must be exact BF16 values")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("nonfinite feature")
        delta = np.subtract(a, b, dtype=np.float64, order="C")
        np.square(delta, out=delta)
        out[sl] = delta.sum(axis=1, dtype=np.float64)
    return out


def _ids(values, ordered=False):
    if ordered and isinstance(values, (set, frozenset, Mapping)):
        raise ValueError("selection must have a fixed raster order")
    ids = list(values)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           or not 0 <= i < N for i in ids):
        raise ValueError("invalid raster index")
    ids = list(map(int, ids))
    if len(set(ids)) != len(ids) or (ordered and ids != sorted(ids)):
        raise ValueError("duplicate index or unsorted selection")
    return set(ids)


def _weights(weights, target):
    if isinstance(weights, Mapping):
        if _ids(weights) != target:
            raise ValueError("weight keys must equal target")
        values = weights
    else:
        values = np.asarray(weights)
        if (values.shape != (N,) or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all() or (values < 0).any()
                or set(np.flatnonzero(values)) != target):
            raise ValueError("expected 576 nonnegative weights positive exactly on target")
    for i in target:
        x = values[i]
        if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
                or not math.isfinite(x) or x <= 0):
            raise ValueError("expected positive finite mask weight")
    return values


def _match(norm, treated, pool):
    """Sorted injection minimizing the sum of squared differences of L2 norms."""
    key = lambda i: (norm[i], i)
    left, right = sorted(treated, key=key), sorted(pool, key=key)
    m, n = len(left), len(right)
    # In row i, column s means i+1 matches among the first i+1+s controls.
    # A prefix minimum compares taking this last control with skipping it.
    width = n-m+1
    best = np.zeros(width, np.float64)
    take = np.ones((m, width), bool)
    y = norm[right]
    for i, t in enumerate(left):
        candidate = best + np.square(norm[t]-y[i:i+width])
        best = np.minimum.accumulate(candidate)
        take[i, 1:] = candidate[1:] < best[:-1]
    s = width-1
    pairs = []
    for i in range(m-1, -1, -1):
        while not take[i, s]:
            s -= 1
        pairs.append([left[i], right[i+s]])
    return pairs[::-1], float(best[-1])


def _plan(squared, selected, target, exclusive, weights):
    d2 = np.asarray(squared)
    if (d2.shape != (N,) or d2.dtype != np.float64 or not np.isfinite(d2).all()
            or (d2 < 0).any() or d2.max() > np.finfo(np.float64).max/(2*N)):
        raise ValueError("expected 576 finite nonnegative FP64 squared costs with finite sums")
    allowed, mask = _ids(selected, ordered=True), _ids(target)
    if exclusive is not None:
        allowed &= _ids(exclusive)
    hit, pool = allowed & mask, allowed - mask
    treated = sorted(hit)
    if weights is not None:
        w = _weights(weights, mask)
        if hit:
            # sorted IDs and first maximum also handle unsigned integer weights.
            treated = [max(treated, key=lambda i: w[i])]
    status = ("empty_allowed" if not allowed else "no_hit" if not hit else
              "insufficient_controls" if len(pool) < len(treated) else "ok")
    info = dict(status=status, allowed_n=len(allowed), hit_n=len(hit), pool_n=len(pool),
                treated=treated, control=[], pairs=[],
                treated_sq=math.fsum(d2[i] for i in treated), control_sq=None,
                mismatch_sq=None, max_gap=None)
    if status == "ok":
        norm = np.sqrt(d2)
        pairs, loss = _match(norm, treated, pool)
        control = sorted(c for _, c in pairs)
        info.update(control=control, pairs=pairs, mismatch_sq=loss,
                    control_sq=math.fsum(d2[i] for i in control),
                    max_gap=float(max(abs(norm[t]-norm[c]) for t, c in pairs)))
    return info


def choose_cost(cost, selected, target, *, exclusive=None):
    """All eligible hits, or an explicit failure. Only status='ok' permits a paired swap."""
    return _plan(cost, selected, target, exclusive, None)


def choose(query, donor, selected, target, *, exclusive=None):
    return choose_cost(cost(query, donor), selected, target, exclusive=exclusive)


def single_cost(cost, selected, target, weights, *, exclusive=None):
    """One maximum-area hit. The control pool still excludes the entire mask."""
    if weights is None:
        raise ValueError("missing mask weights")
    return _plan(cost, selected, target, exclusive, weights)


def single(query, donor, selected, target, weights, *, exclusive=None):
    return single_cost(cost(query, donor), selected, target, weights, exclusive=exclusive)
