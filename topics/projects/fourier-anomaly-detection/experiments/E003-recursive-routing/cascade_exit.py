"""D117. Strict, ordered exits preserving the original teacher calibration ties."""
from typing import NamedTuple

import numpy as np

from tail_exit import _check, _real, _weights


class Rule(NamedTuple):
    cut: np.ndarray         # [draw]
    lower: np.ndarray       # [stage, draw]
    upper: np.ndarray

    def take(self, index):
        return Rule(self.cut[index], self.lower[:, index], self.upper[:, index])


def _validate(rule):
    t, lo, hi = rule
    _check(t.ndim == 1 and t.size and lo.ndim == 2 and lo.shape == hi.shape and
           lo.shape[1] == len(t) and 1 <= len(lo) <= 3 and
           all(np.isfinite(a).all() for a in rule) and (lo <= hi).all(), "invalid rule")
    return len(lo)


def fit(xs, y, weights, *, survivor):
    """Fit each draw. Later fits may drop exited normals but never recompute t."""
    xs = tuple(_real(x, 1) for x in xs)
    y = _real(y, 1)
    _check(1 <= len(xs) <= 3 and all(x.shape == y.shape for x in xs), "bad axes")
    _check(type(survivor) is bool, "specify survivor or independent fit")
    w = _weights(weights, len(y))
    order = y.argsort(kind="stable")
    c = np.cumsum(w[:, order], axis=1, dtype=np.int64)
    n = c[:, -1]
    t = y[order[(c >= (n - n // 20)[:, None]).argmax(1)]]
    del c
    present = w > 0
    live = present.copy()
    above, below = y >= t[:, None], y <= t[:, None]
    lo, hi = [], []
    for x in xs:
        pool = live if survivor else present
        a = np.broadcast_to(x, w.shape)
        l = np.min(a, axis=1, initial=np.inf, where=pool & above)
        h = np.max(a, axis=1, initial=-np.inf, where=pool & below)
        _check((l <= h).all(), "no positive-weight boundary witness")
        left, right = x < l[:, None], x > h[:, None]
        _check(not (live & ((left & above) | (right & below))).any(),
               "moved a calibration alarm or threshold tie")
        live &= ~(left | right)
        lo.append(l)
        hi.append(h)
    _check(np.all(live | ~(present & above & below)), "missing boundary tie")
    return Rule(t, np.stack(lo), np.stack(hi))


def decide(rule, signals, teacher):
    """Lazy scalar oracle for replay checks. No getter is called after the first exit."""
    k = _validate(rule)
    _check(len(rule.cut) == 1 and len(signals) == k, "one rule and one getter per stage")
    for i, get in enumerate(signals):
        x = float(_real(get(), 0))
        if x < rule.lower[i, 0]:
            return False, (i, x)
        if x > rule.upper[i, 0]:
            return True, (2 * k - i, x)
    y = float(_real(teacher(), 0))
    return y > rule.cut[0], (k, y)


def _visible(score, mask):
    x = _real(score, 1, finite=False)
    _check(len(x) == mask.shape[1], "wrong score width")
    visible = mask.any(axis=0)
    _check(np.isfinite(x[visible]).all(), "missing a consumed score")
    return x


def apply(rule, xs, y):
    """Return alarm and visible level [draw, image]. Comparisons only touch live slots."""
    k = _validate(rule)
    _check(len(xs) == k and np.ndim(xs[0]) == 1, "wrong number of stages")
    level = np.full((len(rule.cut), len(xs[0])), k, dtype=np.int8)
    for i, signal in enumerate(xs):
        live = level == k
        if not live.any():
            break
        x = _visible(signal, live)
        left = np.zeros_like(live)
        right = np.zeros_like(live)
        np.less(x, rule.lower[i, :, None], where=live, out=left)
        np.greater(x, rule.upper[i, :, None], where=live, out=right)
        level[left] = i
        level[right] = 2 * k - i
    live = level == k
    alarm = level > k
    if live.any():
        np.greater(_visible(y, live), rule.cut[:, None], where=live, out=alarm)
    return alarm, level


def auc(xs, y, level, positive, weights):
    """Wins plus half ties for low stages, LM, then high stages in reverse order."""
    k = len(xs)
    level, positive = np.asarray(level), np.asarray(positive)
    _check(1 <= k <= 3 and level.ndim == 2 and level.dtype.kind in "iu" and
           ((0 <= level) & (level <= 2*k)).all(), "invalid stages")
    _check(positive.dtype == bool and positive.shape == (level.shape[1],), "invalid labels")
    w = _weights(weights, len(positive), len(level))
    pos, neg = np.flatnonzero(positive), np.flatnonzero(~positive)
    result = np.full(len(w), np.nan)
    if not len(pos) or not len(neg):
        return result
    # Earlier levels contribute all their negative weights. Within each level
    # sort only scores used at that level by at least one draw.
    before = np.zeros(len(w), dtype=np.float64)
    twice = np.zeros_like(before)
    for j, score in enumerate((*xs, y, *reversed(xs))):
        part = level == j
        if not part.any():
            continue
        x = _visible(score, part)
        used = part.any(axis=0)
        ii, jj = pos[used[pos]], neg[used[neg]]
        order = jj[x[jj].argsort(kind="stable")]
        c = np.empty((len(w), 1 + len(order)), dtype=np.float64)
        c[:, 0] = before
        c[:, 1:] = np.where(part[:, order], w[:, order], 0)
        np.cumsum(c, axis=1, out=c)
        left = x[order].searchsorted(x[ii], "left")
        right = x[order].searchsorted(x[ii], "right")
        twice += ((c[:, left] + c[:, right]) * np.where(part[:, ii], w[:, ii], 0)).sum(1)
        before = c[:, -1].copy()
    pairs = before * w[:, pos].sum(axis=1, dtype=np.float64)
    return np.divide(twice, 2*pairs, where=pairs > 0, out=result)
