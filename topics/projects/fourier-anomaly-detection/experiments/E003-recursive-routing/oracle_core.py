"""D95 hindsight bounds. Never use query labels or oracle witnesses online."""

from __future__ import annotations

from numbers import Integral

import numpy as np


Point = tuple[int, int, int, str]


def _scores(values, name):
    x = np.asarray(values)
    if x.ndim != 2 or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite float64 matrix")
    return x


def _mask(values, size, name):
    x = np.asarray(values)
    if x.shape != (size,) or x.dtype != np.bool_:
        raise ValueError(f"{name} must be a boolean query vector")
    return x


def curves(cal, query, labels, tiny) -> dict[str, list[Point]]:
    """Per-product endpoint counts (FP, TP, tiny TP, witness), strict > alarms."""
    cal = _scores(cal, "cal")
    query = _scores(query, "query")
    n, m = cal.shape
    if not n or not m or query.shape[1] != m:
        raise ValueError("need calibration rows, actions and identical action axes")
    y = _mask(labels, len(query), "labels")
    small = _mask(tiny, len(query), "tiny")
    normal = ~y
    if (small & normal).any():
        raise ValueError("tiny must be a subset of positives")

    # Zero-based index of ceil(19*n/20), with no floating-point rank conversion.
    j = n - n // 20 - 1
    thresholds = np.partition(cal, j, axis=0)[j]
    alarm = query > thresholds
    per_mask = [np.count_nonzero(alarm[mask], axis=0) for mask in (normal, y, small)]
    fixed = [(int(f), int(p), int(t), f"arm:{i}")
             for i, (f, p, t) in enumerate(zip(*per_mask))]
    can_hit = alarm.any(axis=1)
    decision = [(int(alarm[normal].all(axis=1).sum()),
                 int(can_hit[y].sum()), int(can_hit[small].sum()), "decision")]

    # A rank-j witness must itself occur. Every observed value in [lo, hi]
    # is attainable, including values strictly inside a row's range.
    lo = np.partition(cal.min(axis=1), j)[j]
    hi = np.partition(cal.max(axis=1), j)[j]
    cuts = np.unique(cal[(cal >= lo) & (cal <= hi)])
    forced = np.sort(query[normal].min(axis=1))
    fp = len(forced) - np.searchsorted(forced, cuts, side="right")

    # Ascending thresholds weakly decrease all three counts. For each FP,
    # only its first (smallest) threshold can improve detection.
    first = np.r_[True, fp[1:] != fp[:-1]]
    cuts, fp = cuts[first], fp[first]
    maximum = query.max(axis=1)

    def hits(mask):
        ordered = np.sort(maximum[mask])
        return len(ordered) - np.searchsorted(ordered, cuts, side="right")

    tp, micro = hits(y), hits(small)
    mixed = []
    for i in range(len(cuts) - 1, -1, -1):
        # Earlier output points have lower FP. Both recalls are monotone.
        if mixed and mixed[-1][1:3] == (tp[i], micro[i]):
            continue
        mixed.append((int(fp[i]), int(tp[i]), int(micro[i]),
                      "threshold:" + float(cuts[i]).hex()))
    return {"fixed": fixed, "decision": decision, "mixed": mixed}


def _count(v):
    if isinstance(v, bool) or not isinstance(v, Integral) or v < 0:
        raise ValueError("counts and finite FP caps must be nonnegative integers")
    return int(v)


def _validate(points):
    for f, p, t, w in points:
        f, p, t = _count(f), _count(p), _count(t)
        if t > p or not isinstance(w, str) or not w:
            raise ValueError("invalid tiny count or witness")
        yield f, p, t, w


def _frontier(rows):
    """Exact three-coordinate skyline, first witness wins equal vectors."""
    # Collapse equal (FP, tiny TP) before sorting the Cartesian sums.
    best = {}
    for row in rows:
        f, p, t, _ = row
        prev = best.get((f, t))
        if prev is None or p > prev[1]:
            best[f, t] = row
    ordered = sorted(best.values(), key=lambda r: (r[0], -r[1], -r[2]))
    # Earlier rows have no more FP. A Fenwick prefix stores the largest TP
    # already seen among rows with at least as many tiny detections.
    levels = sorted({r[2] for r in ordered}, reverse=True)
    rank = {v: i for i, v in enumerate(levels, 1)}
    tree = [-1] * (len(levels) + 1)
    keep = []
    for row in ordered:
        _, p, t, _ = row
        i = rank[t]
        high = -1
        while i:
            high = max(high, tree[i])
            i -= i & -i
        if high >= p:
            continue
        keep.append(row)
        i = rank[t]
        while i < len(tree):
            tree[i] = max(tree[i], p)
            i += i & -i
    return keep


def combine(products: dict[str, list[Point]], max_fp: int | None
            ) -> list[tuple[int, int, int, dict[str, str]]]:
    """Product-wise free choices with a single total FP cap (None = uncapped)."""
    if not isinstance(products, dict) or any(not isinstance(k, str) for k in products):
        raise ValueError("products must be a dictionary with string keys")
    cap = None if max_fp is None else _count(max_fp)
    names = sorted(products)
    states = [(0, 0, 0, None)]
    for name in names:
        options = _frontier(_validate(products[name]))
        # Witnesses are linked, so candidate sums do not copy all prior keys.
        states = _frontier(
            (f + g, p + q, t + u, (path, w))
            for f, p, t, path in states
            for g, q, u, w in options
            if cap is None or f + g <= cap
        )
    output = []
    for f, p, t, path in states:
        picks = []
        for _ in names:
            path, w = path
            picks.append(w)
        output.append((f, p, t, dict(zip(names, reversed(picks)))))
    return output
