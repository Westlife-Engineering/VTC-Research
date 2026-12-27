"""D129. Hindsight bounds at fixed, externally calibrated long and short decisions."""
from __future__ import annotations

from numbers import Integral

import numpy as np

from oracle_core import combine


Triple = tuple[int, int, int]  # FP, TP including tiny, tiny TP


def _count(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0:
        raise ValueError("expected a nonnegative integer count")
    return int(v)


def front(y, tiny, long, short, q) -> dict[Triple, tuple[int, ...]]:
    """One product/branch. A true decision means alarm. Witnesses index the input vectors."""
    vectors = (y, tiny, long, short)
    if not all(isinstance(v, np.ndarray) and not np.ma.isMaskedArray(v)
               and v.ndim == 1 and v.dtype == np.bool_ and v.shape == y.shape for v in vectors):
        raise ValueError("expected four unmasked boolean vectors of equal length")
    y, tiny, long, short = map(np.asarray, vectors)
    q = _count(q)
    if q > len(y) or (tiny & ~y).any():
        raise ValueError("invalid short quota or tiny label outside anomalies")

    wins = (short == y) & (long != y)
    losses = (long == y) & (short != y)
    best = np.where(wins, short, long)
    fp, tp, small = (int(np.count_nonzero(best & mask)) for mask in (~y, y, tiny))
    lo, hi = int(wins.sum()), len(y)-int(losses.sum())
    if lo <= q <= hi:
        # Cover every short win, then spend the rest only on identical decisions.
        selected = wins.copy()
        selected[np.flatnonzero(short == long)[:q-lo]] = True
        return {(fp, tp, small): tuple(np.flatnonzero(selected).tolist())}

    # Outside the interval only one kind of forced loss is needed. With too few
    # short slots remove wins. With too many add losses after using all ties.
    add = q > hi
    eligible, default, miss = (losses, ~losses, q-hi) if add else (wins, wins, lo-q)
    normals, others, smalls = (np.flatnonzero(eligible & mask)
                               for mask in (~y, y & ~tiny, tiny))
    result = {}
    for f in range(max(0, miss-len(others)-len(smalls)), min(miss, len(normals))+1):
        lost_tp = miss-f
        lost_other = min(lost_tp, len(others))
        lost_tiny = lost_tp-lost_other
        selected = default.copy()
        selected[normals[:f]] = add
        selected[others[:lost_other]] = add
        selected[smalls[:lost_tiny]] = add
        result[fp+f, tp-lost_tp, small-lost_tiny] = tuple(np.flatnonzero(selected).tolist())
    return result


def _points(table):
    if not isinstance(table, dict) or not table:
        raise ValueError("a nonempty frontier is required")
    for key in table:
        if not isinstance(key, tuple) or len(key) != 3:
            raise ValueError("expected (fp, tp, tiny_tp)")
        fp, tp, tiny = map(_count, key)
        if tiny > tp:
            raise ValueError("tiny true positives exceed total true positives")
        yield fp, tp, tiny


def join(fronts) -> dict[Triple, tuple[Triple, ...]]:
    """All nondominated sums. Each witness is a key per input stratum, in input order."""
    # D95 combines additive triples exactly, using strings as local witness IDs.
    # A numeric position only identifies the key. Keep original row indices local.
    keys = [sorted(_points(table)) for table in fronts]
    layers = {str(i): [(*point, str(j)) for j, point in enumerate(options)]
              for i, options in enumerate(keys)}
    result = {}
    for fp, tp, tiny, path in combine(layers, max_fp=None):
        result[fp, tp, tiny] = tuple(options[int(path[str(i)])] for i, options in enumerate(keys))
    return result


def target(front, *, max_fp, min_tp) -> Triple:
    """Least count violation first, then most tiny hits, most hits and fewest false alarms."""
    cap, floor = _count(max_fp), _count(min_tp)

    def priority(point):
        f, p, t = point
        return max(f-cap, 0)+max(floor-p, 0), -t, -p, f

    return min(_points(front), key=priority)
