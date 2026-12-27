"""D116. Product-local, weighted rank transport with explicitly lazy late scores."""
from __future__ import annotations

from bisect import bisect_right

import numpy as np


_SIDES = ("L", "H")
_LIMIT = 1 << 18  # bounding the number of score positions per work block


def _options(which, reverse, extreme):
    if not isinstance(which, str) or which not in (*_SIDES, "both"):
        raise ValueError("which must be L, H or both")
    if not all(isinstance(b, (bool, np.bool_)) for b in (reverse, extreme)):
        raise ValueError("expected boolean flags")


def _real(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise ValueError("expected real numbers")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite visible score")
    return a


def _vector(value):
    a = _real(value)
    if a.ndim != 1 or not len(a):
        raise ValueError("expected a nonempty vector")
    return a


def _scalar(value):
    a = _real(value)
    if a.ndim != 0:
        raise ValueError("expected a scalar")
    return float(a)


def _calibration(cal_x, cal_y):
    cx, cy = _vector(cal_x), _vector(cal_y)
    if cx.shape != cy.shape:
        raise ValueError("unpaired calibration scores")
    return cx, cy


def _transport(score, stage, weights, side, u_order, y_order, sorted_y, targets, right):
    """One side in a block. Use exact integer offsets for disjoint weighted CDFs."""
    b, m = weights.shape
    subset = weights*side[:, :m]
    # right[j] counts unweighted calibration u <= sorted target u[j].
    # The prefix at that index counts only copies from this draw and side.
    prefix = np.empty((b, m+1), dtype=weights.dtype)
    prefix[:, 0] = 0
    np.cumsum(subset[:, u_order], axis=1, dtype=weights.dtype, out=prefix[:, 1:])
    eligible = side & (stage == 1) & (prefix[:, -1:] > 0)
    draw, col = np.nonzero(eligible[:, targets])
    if not len(draw):
        return
    ranks = np.maximum(1, prefix[draw, right[col]])
    # Flatten in draw-major order, with each side sorted by increasing y.
    # Rank >= 1 keeps even lower-tail queries out of a previous draw's
    # trailing plateau. An empty side never appears among the indices.
    cumulative = subset[:, y_order].ravel().cumsum(dtype=weights.dtype)
    offset = np.zeros(b, dtype=weights.dtype)
    offset[1:] = cumulative[m-1:-1:m]
    at = np.searchsorted(cumulative, ranks+offset[draw], side="left")-draw*m
    if np.any((at < 0) | (at >= m)):
        raise ArithmeticError("cross-draw order statistic")
    position = targets[col]
    score[draw, position] = sorted_y[at]
    stage[draw, position] = 0


def _cuts(scores, weights):
    order = np.argsort(scores, axis=1, kind="stable")
    counts = np.take_along_axis(weights, order, axis=1).cumsum(axis=1, dtype=weights.dtype)
    total = counts[:, -1]
    rank = total-total//20
    first = (counts >= rank[:, None]).argmax(axis=1)
    draw = np.arange(len(total))
    return scores[draw, order[draw, first]]


def fit_apply(cal_x, cal_y, gate, w, x, y, which, *, reverse=False, extreme=False):
    """Fit and query one product for all draws. Stage 0/1/2 = surrogate/late/direct."""
    _options(which, reverse, extreme)
    cx, cy = _calibration(cal_x, cal_y)
    x = _vector(x)
    # Only metadata is needed on the late channel before choosing stages.
    # Keep ndarray subclasses intact so a guarded column can enforce lazy access.
    if not isinstance(y, np.ndarray):
        y = np.asarray(y)
    if y.shape != x.shape or y.dtype.kind not in "iuf":
        raise ValueError("unpaired query scores")
    w = np.asarray(w)
    if (w.ndim != 2 or w.dtype.kind not in "iu" or w.shape[1] != len(cx)
            or not len(w) or w.min() < 0 or not np.all(w.any(axis=1))):
        raise ValueError("nonnegative integer weights with positive mass required per draw")
    draws, m = w.shape
    n = len(x)
    g = _real(gate)
    if g.ndim == 0:
        g = np.full(draws, float(g))
    if g.shape != (draws,):
        raise ValueError("gate must be scalar or one threshold per draw")
    result = dict(score=np.empty((draws, n)), stage=np.empty((draws, n), np.int8),
                  alarm=np.empty((draws, n), bool), cut=np.empty(draws), top=np.empty(draws),
                  cal_score=np.empty((draws, m)), cal_replaced=np.empty((draws, m), bool),
                  gate=g.copy())
    early = np.concatenate((cx, x))
    u = -early if reverse else early
    u_order = np.argsort(u[:m], kind="stable")
    targets = np.argsort(u, kind="stable")
    right = np.searchsorted(u[u_order], u[targets], side="right")
    y_order = np.argsort(cy, kind="stable")
    sorted_y = cy[y_order]
    block = max(1, min(128, _LIMIT//(m+n)))
    # The flattened CDF needs room for the whole block. Very large unsigned
    # multiplicities take the exact Python-integer path, never floating ranks.
    dtype = np.int64 if int(w.max()) <= np.iinfo(np.int64).max//(block*m) else object
    for start in range(0, draws, block):
        sl = slice(start, start+block)
        weights = w[sl].astype(dtype, copy=False)
        top = np.where(w[sl] > 0, cx, -np.inf).max(axis=1)
        low = early[None, :] < g[sl, None]
        score = np.empty(low.shape)
        score[:, :m] = cy
        stage = np.ones(low.shape, np.int8)
        if extreme:
            i, j = np.nonzero(early[None, :] > top[:, None])
            score[i, j] = early[j]
            stage[i, j] = 2
        if which in ("L", "both"):
            _transport(score, stage, weights, low, u_order, y_order, sorted_y, targets, right)
        if which in ("H", "both"):
            _transport(score, stage, weights, ~low, u_order, y_order, sorted_y, targets, right)
        # No positive-weight calibration key can be extreme. Zero-weight
        # positions are still returned as if individually queried.
        cut = _cuts(score[:, :m], weights)
        visible = score[:, m:]
        stages = stage[:, m:]
        i, j = np.nonzero(stages == 1)
        if len(i):
            visible[i, j] = _real(y[j])
        result["score"][sl] = visible
        result["stage"][sl] = stages
        result["alarm"][sl] = (stages == 2) | (visible > cut[:, None])
        result["cut"][sl] = cut
        result["top"][sl] = top
        result["cal_score"][sl] = score[:, :m]
        result["cal_replaced"][sl] = stage[:, :m] == 0
    return result


def single(cal_x, cal_y, gate_scalar, x_scalar, read_y, which, *, reverse=False, extreme=False):
    """Independent, unweighted one-query reference. Only stage 1 invokes read_y."""
    _options(which, reverse, extreme)
    cx, cy = _calibration(cal_x, cal_y)
    gate, x = _scalar(gate_scalar), _scalar(x_scalar)
    early, late = cx.tolist(), cy.tolist()
    top = max(early)
    pools = {}
    for key in _SIDES:
        if which != "both" and which != key:
            continue
        indices = [i for i, value in enumerate(early) if (value < gate) == (key == "L")]
        if indices:
            us = sorted(-early[i] if reverse else early[i] for i in indices)
            ys = sorted(late[i] for i in indices)
            pools[key] = us, ys

    def surrogate(value):
        key = "L" if value < gate else "H"
        if key not in pools:
            return None
        us, ys = pools[key]
        r = bisect_right(us, -value if reverse else value)
        return ys[max(1, r)-1]

    keys = []
    for old, value in zip(late, early, strict=True):
        moved = surrogate(value)
        keys.append(old if moved is None else moved)
    keys.sort()
    cut = keys[len(keys)-len(keys)//20-1]
    if extreme and x > top:
        return True, 2, x, cut, top
    score = surrogate(x)
    if score is not None:
        return score > cut, 0, score, cut, top
    score = _scalar(read_y())
    return score > cut, 1, score, cut, top
