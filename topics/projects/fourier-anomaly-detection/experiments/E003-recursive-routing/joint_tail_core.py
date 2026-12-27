"""D121. Weighted two-coordinate exclusion tests and an independent lazy request path."""
from __future__ import annotations

from typing import NamedTuple
import numpy as np

from tail_exit import _check, _real, _weights, bounds


PARENT = "e112_p16_both"
LOW, UNION, HIGH = NEW = ("e121_joint_low", "e121_union_low", "e121_joint_high")
RULES = {PARENT: "both", LOW: "joint_low", UNION: "union_low", HIGH: "joint_high"}


class Fit(NamedTuple):
    cut: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lower8: np.ndarray
    axis: np.ndarray
    prefix: np.ndarray
    suffix: np.ndarray

    def take(self, sl):
        return Fit(self.cut[sl], self.lower[sl], self.upper[sl], self.lower8[sl],
                   self.axis, self.prefix[sl], self.suffix[sl])


def _inputs(a, b, y):
    a, b, y = (_real(x, 1) for x in (a, b, y))
    _check(len(a) and a.shape == b.shape == y.shape, "unaligned d8, d16 and P61")
    return a, b, y


def fit(a, b, y, w):
    """Row per fit. Repeated observations affect t but block exactly like one witness."""
    a, b, y = _inputs(a, b, y)
    w = _weights(w, len(y))
    t, l, h = bounds(b, y, w)
    ix = np.argsort(a, kind="stable")
    x, z, late = a[ix], b[ix], y[ix]
    live = w[:, ix] > 0
    u = live & (late >= t[:, None])
    lo8 = x[u.argmax(axis=1)]
    # At insertion point j, prefix[j] covers [0,j), suffix[j] covers [j,n).
    prefix = np.full((len(w), len(x)+1), np.inf)
    np.copyto(prefix[:, 1:], z, where=u)
    np.minimum.accumulate(prefix, axis=1, out=prefix)
    suffix = np.full_like(prefix, -np.inf)
    np.copyto(suffix[:, :-1], z, where=live & (late <= t[:, None]))
    backwards = suffix[:, ::-1]
    np.maximum.accumulate(backwards, axis=1, out=backwards)
    assert np.array_equal(l, prefix[:, -1]) and np.array_equal(h, suffix[:, 0])
    return Fit(t, l, h, lo8, x, prefix, suffix)


def apply(rule, a, b, y):
    """Offline matrix [draw, image]. Stages 0,1,2 keep the parent visible key order."""
    b = _real(b, 1)
    a, y = (_real(v, 1, finite=False) for v in (a, y))
    _check(len(b) and a.shape == b.shape == y.shape, "unaligned d8, d16 and P61")
    base = np.ones((len(rule.cut), len(a)), np.int8)
    base[b < rule.lower[:, None]] = 0
    base[b > rule.upper[:, None]] = 2
    active = base == 1
    # Parent needs y on every pending query, all three extensions first need a.
    visible = active.any(axis=0)
    _check(np.isfinite(a[visible]).all() and np.isfinite(y[visible]).all(), "missing pending field")
    a = np.where(visible, a, 0.)
    # Include ALL tied first coordinates on either side; equality in both blocks.
    right = np.searchsorted(rule.axis, a, side="right")
    left = np.searchsorted(rule.axis, a, side="left")
    low = active & (b < rule.prefix[:, right])
    high = active & (b > rule.suffix[:, left])
    union = active & (a < rule.lower8[:, None])
    assert not np.any(union & ~low)
    stages = {PARENT: base, LOW: np.where(low, np.int8(0), base),
              UNION: np.where(union, np.int8(0), base), HIGH: np.where(high, np.int8(2), base)}
    result = {}
    for arm, level in stages.items():
        alarm = level == 2
        np.greater(y, rule.cut[:, None], out=alarm, where=level == 1)
        result[arm] = alarm, level
    return result


class Request(NamedTuple):
    arm: str
    cut: float
    lower: float
    upper: float
    table: np.ndarray


def prepare(arm, a, b, y):
    """Unweighted one-product deployment form. Only store required frontier knots."""
    _check(arm in RULES, "unknown rule")
    a, b, y = _inputs(a, b, y)
    t = float(np.sort(y)[len(y)-len(y)//20-1])
    u, v = y >= t, y <= t
    if arm == PARENT:
        table = np.empty(0, dtype=np.float64)
    elif arm == UNION:
        table = np.array([min(a[u])])
    else:
        # Reflect both axes for high to reuse a low-side search. Equal a: smallest b first.
        sign, keep = (-1, v) if arm == HIGH else (1, u)
        frontier = []
        for x, z in sorted(zip(sign*a[keep], sign*b[keep], strict=True)):
            if not frontier or z < frontier[-1][1]:
                frontier.append((x, z))
        table = np.array(frontier, dtype=np.float64)
    table.flags.writeable = False
    return Request(arm, t, float(min(b[u])), float(max(b[v])), table)


def decide(rule, b, read8, read_late):
    """Return (alarm, visible key). The caller caches the tap state needed for continuing."""
    b = float(_real(b, 0))
    if b < rule.lower:
        return False, (0, b)
    if b > rule.upper:
        return True, (2, b)
    if rule.arm != PARENT:
        a = float(_real(read8(), 0))
        high = rule.arm == HIGH
        if rule.arm == UNION:
            stop = a < rule.table[0]
        else:
            sign = -1 if high else 1
            j = rule.table[:, 0].searchsorted(sign*a, side="right")
            stop = j == 0 or sign*b < rule.table[j-1, 1]
        if stop:
            return high, (2 if high else 0, b)
    y = float(_real(read_late(), 0))
    return y > rule.cut, (1, y)
