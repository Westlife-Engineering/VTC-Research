"""Exact two-square diagnostics on sealed E002 primary (10% area, 1% hotspot) grids.

First, verify the packet and seal externally. Open grid.z in binary mode, pass
decode(buf, uid, w, h, pred['methods'][name]) and freeze the returned .joint
coordinates alongside .greedy. This stage consumes no labels or masks.

Only after freezing the blind selections, call component(w, h, x, y) with
one tiny image's native component pixel coordinates (one-dimensional x, y).
Reuse this object for all methods and arms on that component. diagnose(pair,
region) computes the score penalty of requiring >=50% coverage of this one
component. It never returns GT-assisted windows. The fields joint_total,
greedy_total, best_feasible and gap_num are integer numerators with the same
per-map denominator pair.denom. gain and gap are differences of SUMS of the
two window densities. Never compare raw numerators across maps.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
import zlib

import numpy as np

from signalops.windows import PRIMARY, greedy, grid, tie

(AREA, HOT), = PRIMARY


@lru_cache(maxsize=32)
def _axes(w, h):
    x, y, s, _ = grid(w, h, AREA)
    # Shape and search indices include the final flush-to-edge positions, even
    # when the last step differs from the regular stride.
    def axis(a):
        u = np.unique(a)
        return u, np.searchsorted(u, u-s, side='right'), np.searchsorted(u, u+s)
    return axis(x), axis(y)


def _neighbors(w, h, values):
    """Best non-overlapping partner score per square. Four directional extrema."""
    horizontal, vertical = _axes(w, h)
    scores = values.reshape(len(vertical[0]), len(horizontal[0]))

    def best(v, axis):
        _, lo, hi = axis
        left = np.r_[-1, np.maximum.accumulate(v)]
        right = np.r_[np.maximum.accumulate(v[::-1])[::-1], -1]
        return np.maximum(left[lo], right[hi])

    cols = best(scores.max(axis=0), horizontal)
    rows = best(scores.max(axis=1), vertical)
    return np.maximum(rows[:, None], cols[None, :]).ravel()


@dataclass(frozen=True)
class PairResult:
    w: int
    h: int
    denom: int
    greedy: tuple
    joint: tuple
    greedy_total: int
    joint_total: int
    _greedy_indices: tuple = field(repr=False)
    _joint_indices: tuple = field(repr=False)
    _values: np.ndarray = field(repr=False, compare=False)
    _totals: np.ndarray = field(repr=False, compare=False)

    @property
    def gain(self):
        return (self.joint_total-self.greedy_total)/self.denom


def select(uid, w, h, values, denom, *, expected=None):
    """Blind O(n) search after geometry setup, using exact integer scores.

    Keep the original ordered greedy pair if globally optimal. Otherwise order
    each maximizing pair by higher score then smaller E002 tie digest. Choose
    the largest first score, then the smallest first and second digests.
    """
    x, y, s, valid = grid(w, h, AREA)
    v = np.asarray(values)
    if (v.shape != x.shape or v.dtype.kind not in 'iu' or not 0 < denom < 2**62
            or int(v.min()) < 0 or int(v.max()) > denom):
        raise ValueError('invalid primary scores or denominator')
    v = v.astype(np.int64, copy=True)
    orig = greedy(uid, w, h, AREA, v, denom)
    if expected is not None and list(expected) != orig:
        raise ValueError('primary greedy replay disagrees with seal')
    i, j = (int(np.flatnonzero((x == a) & (y == b)).item())
            for a, b in (orig[:2], orig[2:4]))
    partners = _neighbors(w, h, v)
    totals = np.where(valid, v+partners, -1)
    best = int(totals.max())
    old = int(v[i]+v[j])
    if best < old:
        raise ValueError('directional extrema lost greedy solution')
    a, b = i, j
    if best > old:
        def winner(mask):
            maximum = v.max(where=mask, initial=-1)
            ids = np.flatnonzero(mask & (v == maximum))
            return int(min(ids, key=lambda k: tie(uid, x[k], y[k], s)))
        a = winner(totals == best)
        b = winner((abs(x-x[a]) >= s) | (abs(y-y[a]) >= s))
        if int(v[a]+v[b]) != best:
            raise ValueError('joint score recovery failed')
    v.flags.writeable = totals.flags.writeable = False
    loc = tuple(map(int, (x[a], y[a], x[b], y[b], s)))
    return PairResult(w, h, int(denom), tuple(orig[:5]), loc, old, best, (i, j), (a, b), v, totals)


def decode(buf, uid, w, h, entry):
    """Read a sealed contiguous zlib record. Validate layout and replay the primary pair."""
    offset, length = entry['integrals']
    variants = entry['windows']
    keys = [(area, hot) for area, hot, *_ in variants]
    if (offset < 0 or length <= 0 or len(keys) != len(set(keys)) or (AREA, HOT) not in keys):
        raise ValueError('invalid grid offset or variants')
    buf.seek(offset)
    raw = buf.read(length)
    stream = zlib.decompressobj()
    decoded = stream.decompress(raw)
    if len(raw) != length or not stream.eof or stream.unused_data:
        raise ValueError('truncated or extra grid data')
    flat = np.frombuffer(decoded, dtype='<i4')
    fractions = list(dict.fromkeys(hot for _, hot in keys))
    pos = 4*len(fractions)
    header = flat[:pos].reshape(len(fractions), 4)[fractions.index(HOT)]
    hi, same, empty, error = map(int, header)
    quota = w*h*HOT - 1000*hi
    if (error or hi < 0 or hi+same > w*h or not 0 < quota <= 1000*same
            or empty != int(same == w*h) or bool(empty) != entry['empty']):
        raise ValueError('inconsistent primary hotspot header')
    for area, hot, *expected in variants:
        x, _, side, _ = grid(w, h, area)
        end = pos+2*len(x)
        if (area, hot) == (AREA, HOT):
            counts = flat[pos:end].reshape(len(x), 2).astype(np.int64)
            if ((counts < 0).any() or (counts > [hi, same]).any()
                    or (counts.sum(axis=1) > side*side).any()):
                raise ValueError('inconsistent primary integral counts')
            denom = 1000*same*side*side
            if denom >= 2**62:
                raise ValueError('two-score sum exceeds int64 bound')
            values = counts[:, 0]*(1000*same) + counts[:, 1]*quota
            target = expected
        pos = end
    if pos != len(flat):
        raise ValueError('wrong grid length')
    return select(uid, w, h, values, denom, expected=target)


@dataclass(frozen=True)
class Component:
    w: int
    h: int
    pixels: int
    counts: np.ndarray = field(repr=False, compare=False)


def component(w, h, x, y):
    """Count a native domain in all squares via rectangle updates on the grid of origins."""
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 1 or not x.size or x.shape != y.shape or x.dtype.kind not in 'iu'
            or y.dtype.kind not in 'iu' or x.min() < 0 or x.max() >= w or y.min() < 0 or y.max() >= h):
        raise ValueError('expected nonempty native component coordinates')
    x, y = x.astype(np.int64), y.astype(np.int64)
    if np.unique(y*w+x).size != x.size:
        raise ValueError('repeated pixel in component')
    (xs, *_), (ys, *_) = _axes(w, h)
    side = grid(w, h, AREA)[2]
    # A pixel p belongs to windows with p-side < origin <= p.
    lo, hi = np.searchsorted(xs, [x-side, x], side='right')
    top, bottom = np.searchsorted(ys, [y-side, y], side='right')
    diff = np.zeros((len(ys)+1, len(xs)+1), dtype=np.int64)
    for rows, cols, change in ((top, lo, 1), (top, hi, -1), (bottom, lo, -1), (bottom, hi, 1)):
        np.add.at(diff, (rows, cols), change)
    counts = diff.cumsum(0).cumsum(1)[:-1, :-1].ravel()
    counts.flags.writeable = False
    return Component(w, h, int(x.size), counts)


def _split_best(pair, counts, need, best):
    """Two partial hits. Sweep by x and by y, querying prior disjoint windows.

    A Fenwick tree over negated hit counts stores prefix maxima, so each query
    asks for the best partner covering at least the missing pixels. O(m log m)
    for m partial windows, including disjoint pairs spanning both axes.
    """
    idx = np.flatnonzero((counts > 0) & (counts < need))
    if idx.size < 2 or 2*int(counts[idx].max()) < need:
        return best
    x, y, side, _ = grid(pair.w, pair.h, AREA)
    hits = counts[idx].tolist()
    levels = sorted(set(-n for n in hits))
    add_at = [bisect_right(levels, -n) for n in hits]
    query_at = [bisect_right(levels, n-need) for n in hits]
    values = pair._values[idx].tolist()
    for axis in (x, y):
        pos = axis[idx].tolist()
        order = sorted(range(len(pos)), key=pos.__getitem__)
        tree = [-1]*(len(levels)+1)
        start = 0
        for i in order:
            while pos[order[start]] <= pos[i]-side:
                j = order[start]
                k = add_at[j]
                while k < len(tree):
                    tree[k] = max(tree[k], values[j])
                    k += k & -k
                start += 1
            k = query_at[i]
            while k:
                if tree[k] >= 0:
                    best = max(best, values[i]+tree[k])
                k -= k & -k
    return best


def diagnose(pair, region):
    """Score one tiny component after blind selection. gap_num is exact, gap is in density units.

    covered: joint reaches half. tied: joint misses but another maximum reaches half.
    strict: every half-covering pair sacrifices score. unreachable: no legal half-cover.
    """
    if (pair.w, pair.h) != (region.w, region.h):
        raise ValueError('component and score grid dimensions differ')
    counts = region.counts
    need = (region.pixels+1)//2

    def covered(indices):
        i, j = indices
        return int(counts[i]+counts[j])

    g, j = covered(pair._greedy_indices), covered(pair._joint_indices)
    if j >= need:
        best, status = pair.joint_total, 'covered'
    else:
        # Either one window already suffices, or both must contribute a partial hit.
        best = int(pair._totals.max(where=counts >= need, initial=-1))
        if best != pair.joint_total:
            best = _split_best(pair, counts, need, best)
        status = 'unreachable' if best < 0 else ('tied' if best == pair.joint_total else 'strict')
    gap = pair.joint_total-best if best >= 0 else None
    return dict(greedy_pixels=g, joint_pixels=j, pixels=region.pixels, feasible=best >= 0,
                best_feasible=best if best >= 0 else None, gap_num=gap,
                gap=gap/pair.denom if gap is not None else None, status=status)
