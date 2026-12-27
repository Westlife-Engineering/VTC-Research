"""Score all native 10% window pairs for one tiny image after blind selection.

Input components must partition the entire foreground in E002 component order.
Only integer coverage counts and image miss flags are returned, never a chosen
GT pair. Illegal entries have dummy 0/False values and must be excluded from
extrema over a subset of pairs. See GEOMETRY.md.
"""
from functools import lru_cache
from operator import index

import numpy as np

from signalops.windows import grid


@lru_cache(maxsize=8)
def _legal(w, h):
    """Half-open squares may touch on either axis, including the flush edges."""
    x, y, side, _ = grid(w, h, 10)
    mask = np.abs(x[:, None] - x) >= side
    mask |= np.abs(y[:, None] - y) >= side
    mask.flags.writeable = False
    return mask


def _check(w, h, components):
    if not isinstance(components, tuple) or not components:
        raise ValueError('expected a nonempty tuple of native components')
    n = len(grid(w, h, 10)[0])
    for c in components:
        if ((c.w, c.h) != (w, h) or not 0 < c.pixels <= w*h
                or c.counts.shape != (n,) or c.counts.dtype.kind not in 'iu'):
            raise ValueError('incompatible component geometry or counts')


def matrices(w, h, components):
    """Return symmetric int32 domain counts, bool complete misses, and int cap.

    The ceiling is image-specific. Every domain must use the SAME pair of
    squares. Reuse the returned arrays for all arms and methods on this image.
    """
    _check(w, h, components)
    legal = _legal(w, h)
    coverage = np.zeros(legal.shape, dtype=np.int32)
    empty = np.ones(len(legal), dtype=bool)
    # Accumulate one domain at a time. No (domains, n, n) working array.
    total = np.empty(legal.shape, dtype=np.int64)
    reached = np.empty(legal.shape, dtype=bool)
    for c in components:
        if c.counts.min() < 0 or c.counts.max() > c.pixels:
            raise ValueError('component counts outside its pixel range')
        counts = c.counts.astype(np.int64, copy=False)
        empty &= counts == 0
        np.add(counts[:, None], counts, out=total)
        np.greater_equal(total, (int(c.pixels)+1)//2, out=reached)
        coverage += reached
    coverage[~legal] = 0
    miss = empty[:, None] & empty
    miss &= legal
    # Counts are nonnegative. The native E002 grid guarantees a legal pair.
    return coverage, miss, int(coverage.max())


def hits(components, i, j):
    """Per-component int64 covered pixels for a legal pair of flat grid indices."""
    if not isinstance(components, tuple) or not components:
        raise ValueError('expected a nonempty tuple of native components')
    w, h = components[0].w, components[0].h
    _check(w, h, components)
    legal = _legal(w, h)
    i, j = index(i), index(j)
    if not (0 <= i < len(legal) and 0 <= j < len(legal) and legal[i, j]):
        raise ValueError('expected two in-range, non-overlapping native squares')
    return np.fromiter((int(c.counts[i]) + int(c.counts[j]) for c in components),
                       dtype=np.int64, count=len(components))
