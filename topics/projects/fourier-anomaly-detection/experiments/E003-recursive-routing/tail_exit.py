"""D112. Product-wise calibration and visible ranking for strict one- or two-tail exits."""
import numpy as np


MODES = ("low", "high", "both")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _real(a, ndim, *, finite=True):
    a = np.asarray(a)
    _check(a.ndim == ndim and a.dtype.kind in "iuf", "wrong shape or non-real score")
    a = a.astype(np.float64, copy=False)
    if finite:
        _check(np.isfinite(a).all(), "nonfinite score")
    return a


def _weights(w, n, draws=None):
    w = np.asarray(w)
    _check(w.ndim == 2 and len(w) and w.shape[1] == n and n and
           (draws is None or len(w) == draws), "bad weight shape")
    _check(w.dtype.kind in "iu" and w.min() >= 0 and (w.max(axis=1) > 0).all(),
           "nonnegative integer multiplicities with positive row totals required")
    limit = np.iinfo(np.int64).max
    if int(w.max()) > limit // n:
        _check(all(sum(map(int, row)) <= limit for row in w), "weight sum exceeds int64")
    return w


def bounds(x, y, w):
    """Weighted calibration. Return one late threshold and two early bounds per draw."""
    x, y = _real(x, 1), _real(y, 1)
    _check(x.shape == y.shape, "unpaired calibration scores")
    w = _weights(w, len(x))
    order = y.argsort(kind="stable")
    cumulative = np.cumsum(w[:, order], axis=1, dtype=np.int64)
    n = cumulative[:, -1]
    t = y[order[(cumulative >= (n - n // 20)[:, None]).argmax(axis=1)]]
    present = w > 0
    a = np.broadcast_to(x, w.shape)
    l = np.min(a, axis=1, initial=np.inf, where=present & (y >= t[:, None]))
    h = np.max(a, axis=1, initial=-np.inf, where=present & (y <= t[:, None]))
    # At least one positive-weight item at y == t belongs to both sets.
    _check((l <= h).all(), "invalid calibration bracket")
    return t, l, h


def _late(y, stage):
    """The batch may lack scores for images that never reach the second stage."""
    y = _real(y, 1, finite=False)
    _check(len(y) == stage.shape[1], "unpaired secondary scores")
    visible = (stage == 1).any(axis=0)
    _check(np.isfinite(y[visible]).all(), "nonfinite visible secondary score")
    return np.where(visible, y, 0.0)


def apply(x, y, t, l, h, mode):
    """Offline replay. Arrays are [draw, image]. Stages 0/1/2 mean low/continue/high."""
    _check(mode in MODES, "unknown tail mode")
    x = _real(x, 1)
    t, l, h = (_real(np.atleast_1d(v), 1) for v in (t, l, h))
    _check(len(t) and t.shape == l.shape == h.shape and (l <= h).all(), "bad bounds")
    stage = np.ones((len(t), len(x)), dtype=np.int8)
    if mode != "high":
        stage[x < l[:, None]] = 0
    if mode != "low":
        stage[x > h[:, None]] = 2
    late = _late(y, stage)
    alarm = stage == 2
    np.greater(late, t[:, None], where=stage == 1, out=alarm)
    return alarm, stage


def decide(x, t, l, h, mode, secondary):
    """One request. Return alarm, stage and the only ranking key visible to the rule."""
    _check(mode in MODES, "unknown tail mode")
    x, t, l, h = (float(_real(a, 0)) for a in (x, t, l, h))
    _check(l <= h, "bad bounds")
    if mode != "high" and x < l:
        return False, 0, (0, x)
    if mode != "low" and x > h:
        return True, 2, (2, x)
    y = float(_real(secondary(), 0))
    return y > t, 1, (1, y)


def auc(x, y, stage, positive, weights=None):
    """AUROC of the visible lexicographic keys, with optional image multiplicities."""
    x = _real(x, 1)
    stage, positive = np.asarray(stage), np.asarray(positive)
    _check(stage.ndim == 2 and len(stage) and stage.shape[1] == len(x) and
           stage.dtype.kind in "iu" and ((stage >= 0) & (stage <= 2)).all(), "bad stages")
    _check(positive.shape == x.shape and positive.dtype == bool, "bad positive mask")
    y = _late(y, stage)
    draws = len(stage)
    w = (np.broadcast_to(np.int8(1), stage.shape) if weights is None else
         _weights(weights, len(x), draws))
    result = np.full(draws, np.nan)
    pos, neg = np.flatnonzero(positive), np.flatnonzero(~positive)
    if not len(pos) or not len(neg):
        return result

    # Within each stage the score order is fixed across draws. Earlier stages
    # contribute their entire negative weight to every positive in this stage.
    def spans(score):
        order = neg[score[neg].argsort(kind="stable")]
        ordered = score[order]
        left = ordered.searchsorted(score[pos], side="left")
        right = ordered.searchsorted(score[pos], side="right")
        return order, left, right

    early = spans(x)
    sp, wp = stage[:, pos], w[:, pos]
    c = np.zeros((draws, len(neg) + 1), dtype=np.float64)
    twice = np.zeros(draws, dtype=np.float64)
    for level, (order, left, right) in enumerate((early, spans(y), early)):
        c[:, 0] = c[:, -1]
        c[:, 1:] = np.where(stage[:, order] == level, w[:, order], 0)
        np.cumsum(c, axis=1, out=c)
        wins = c[:, left] + c[:, right]
        wins *= wp
        twice += np.sum(wins, axis=1, where=sp == level)
    count = c[:, -1] * wp.sum(axis=1, dtype=np.float64)
    return np.divide(twice, 2 * count, out=result, where=count > 0)
