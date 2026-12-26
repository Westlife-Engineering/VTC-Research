"""All legal greedy tie outcomes and globally optimal pairs on the sealed D/H grid."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import fsum
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from signalops.windows import grid

if TYPE_CHECKING:
    from redistribution.joint import PairResult


def _packed(mask):
    counts = mask.sum(axis=1, dtype=np.int64)
    if not counts.all():
        raise ValueError("a selected endpoint has no maximizing partner")
    bits = np.packbits(mask, axis=1, bitorder="little")
    counts.flags.writeable = bits.flags.writeable = False
    return counts, bits


@lru_cache(maxsize=8)
def _geometry(w, h):
    x, y, s, valid = grid(w, h, 10)
    legal = (np.abs(x[:, None]-x) >= s) | (np.abs(y[:, None]-y) >= s)
    assert np.array_equal(legal.any(axis=1), valid)
    legal.flags.writeable = False
    layout = sha256(np.asarray([x, y], dtype="<i8")).digest()
    return x, y, s, valid, legal, layout, _packed(legal[valid])


@dataclass(frozen=True, eq=False, repr=False)
class Orbit:
    """One map at a time. Retain only describe() across the blind/score boundary."""
    _size: int
    _roots: np.ndarray
    _first: np.ndarray
    _joint: np.ndarray
    _counts: np.ndarray
    _bits: np.ndarray
    _description: dict

    def describe(self):
        return dict(self._description)

    def contains(self, i, j):
        """Test an ordered greedy pair by zero-based indices in grid raster order."""
        i, j = index(i), index(j)
        if not (0 <= i < self._size and 0 <= j < self._size):
            return False
        a = self._roots.searchsorted(i)
        return bool(a < len(self._roots) and self._roots[a] == i and self._first[a]
                    and int(self._bits[a, j//8]) & (1 << (j % 8)))

    def score(self, coverage, miss):
        """Average whole-image endpoints over random tie orders. Never return GT choices."""
        n = self._size
        if (coverage.shape != (n, n) or miss.shape != (n, n)
                or coverage.dtype.kind not in "iu" or miss.dtype != np.bool_):
            raise ValueError("expected square integer coverage and Boolean miss matrices")
        # Each active row has at least one eligible column. Bound temporary
        # coordinate arrays even if every compatible pair ties.
        stats = np.empty((len(self._roots), 4), dtype=np.int64)
        for a in range(0, len(self._roots), 64):
            block = slice(a, a+64)
            mask = np.unpackbits(self._bits[block], axis=1, count=n, bitorder="little")
            rows, j = np.nonzero(mask)
            i = self._roots[block][rows]
            hits, absent = coverage[i, j], miss[i, j]
            if (not np.array_equal(hits, coverage[j, i])
                    or not np.array_equal(absent, miss[j, i])):
                raise ValueError("reachable pair endpoints must be symmetric")
            if int(hits.min()) < 0 or int(hits.max()) > (2**63-1)//n:
                raise ValueError("invalid or unsafe covered-domain count")
            counts = self._counts[block]
            start = np.cumsum(counts)-counts
            part = stats[block]
            part[:, 0] = np.minimum.reduceat(hits, start)
            part[:, 1] = np.maximum.reduceat(hits, start)
            part[:, 2] = np.add.reduceat(hits, start, dtype=np.int64)
            part[:, 3] = np.add.reduceat(absent, start, dtype=np.int64)

        k = self._counts[self._first]
        lo, hi, total, missed = stats[self._first].T
        joint = stats[self._joint]
        return dict(expected=fsum(total/k)/len(k), lo=int(lo.min()), hi=int(hi.max()),
                    miss_expected=fsum(missed/k)/len(k),
                    miss_lo=int((missed == k).all()), miss_hi=int(missed.any()),
                    joint_lo=int(joint[:, 0].min()), joint_hi=int(joint[:, 1].max()))


def build(pair: PairResult) -> Orbit:
    """Consume only joint.select/decode output, including best totals for each endpoint."""
    x, y, side, valid, legal, layout, flat = _geometry(pair.w, pair.h)
    scores, totals = pair._values, pair._totals
    if (scores.shape != x.shape or scores.dtype != np.int64 or totals.shape != x.shape
            or totals.dtype != np.int64 or not 0 < pair.denom < 2**62
            or int(scores.min()) < 0 or int(scores.max()) > pair.denom
            or int(totals.max()) != pair.joint_total):
        raise ValueError("invalid primary PairResult")
    top = scores.max(where=valid, initial=-1)
    first = valid & (scores == top)
    joint = valid & (totals == pair.joint_total)
    roots = np.flatnonzero(first | joint)
    first, joint = first[roots], joint[roots]
    target = totals[roots] - scores[roots]
    if len(roots) == int(valid.sum()) and first.all() and joint.all() and (target == top).all():
        counts, bits = flat
    else:
        counts, bits = _packed(legal[roots] & (scores == target[:, None]))

    ordered = int(counts[first].sum())
    # A greedy pair can occur in reverse iff both scores equal the feasible maximum.
    reciprocal = int(counts[first & (target == top)].sum())
    joint_ordered = int(counts[joint].sum())
    if not ordered or not joint_ordered or reciprocal % 2 or joint_ordered % 2:
        raise ValueError("inconsistent ordered and unordered tie counts")

    # Prefix with a version and fixed-size fields. Every remaining shape is
    # determined by the grid size and root count. The bit rows are shared by
    # the greedy and joint sets, with separate flags for inclusion in each.
    digest = sha256(b"E002/ties/orbit-v1\0" + layout)
    digest.update(np.asarray([pair.w, pair.h, side, len(x), len(roots), pair.denom,
                              pair.greedy_total, pair.joint_total, *pair._greedy_indices,
                              *pair._joint_indices, *pair.greedy, *pair.joint], dtype="<i8"))
    for a in (scores, totals, roots):
        digest.update(np.ascontiguousarray(a, dtype="<i8"))
    for a in (first, joint, bits):
        digest.update(a)
    description = dict(fingerprint=digest.hexdigest(), ordered=ordered,
                       unordered=ordered-reciprocal//2, joint_pairs=joint_ordered//2,
                       first=int(first.sum()))
    orbit = Orbit(len(x), roots, first, joint, counts, bits, description)
    for ids, coords, total, group in ((pair._greedy_indices, pair.greedy, pair.greedy_total, first),
                                      (pair._joint_indices, pair.joint, pair.joint_total, joint)):
        i, j = ids
        a = roots.searchsorted(i)
        if (a == len(roots) or roots[a] != i or not group[a] or not 0 <= j < len(x)
                or not legal[i, j] or int(scores[i]+scores[j]) != total
                or totals[i] != total or (x[i], y[i], x[j], y[j], side) != coords):
            raise ValueError("original selection not in its orbit")
    return orbit
