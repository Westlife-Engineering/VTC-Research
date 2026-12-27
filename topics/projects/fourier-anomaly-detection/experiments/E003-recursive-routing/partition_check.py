"""R104 CPU witness. No model, policy implementation, manifests or scorer imports."""
from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np


class Plan(NamedTuple):
    labels: np.ndarray    # [144,4], local restricted growth strings
    anchors: np.ndarray   # [192], ascending original raster positions
    counts: np.ndarray    # [144], number of clusters per macrocell
    members: np.ndarray   # [192,4], indexed by anchor rank, -1 at the right
    loss: float           # total SSE (not multiplied by 12)


MODES = ("dp", "shift", "uniform", "gain", "risk")
_GRID = np.arange(576, dtype=np.int64).reshape(12, 2, 12, 2).transpose(0, 2, 1, 3).reshape(144, 4)
_UNIFORM = (np.indices((12, 12)).sum(axis=0).ravel() % 3 == 0)
_U, _V = np.triu_indices(4, k=1)


def _partitions():
    # Filter all words in lexical order. Grouping by k preserves tie priority.
    words = [w for w in product(range(4), repeat=4)
             if w[0] == 0 and all(w[i] <= 1 + max(w[:i]) for i in (1, 2, 3))]
    words.sort(key=max)
    labels = np.array(words, dtype=np.int64)
    same = labels[:, :, None] == labels[:, None, :]
    size = same.sum(axis=-1)
    factor = np.where(same[:, _U, _V], 12 // size[:, _U], 0)
    bounds = np.bincount(labels.max(axis=1))
    assert bounds.tolist() == [1, 7, 6, 1]
    return labels, factor.T.astype(np.float64), np.r_[0, bounds.cumsum()]


_WORDS, _FACTOR, _BOUND = _partitions()


def _local(edges):
    """Compute twelve times the objective separately for all 15 partitions."""
    losses = np.zeros((len(edges), len(_WORDS)), dtype=np.float64)
    # Explicit accumulation, without matrix-product reduction or division by 3.
    for j in range(6):
        losses += edges[:, j, None] * _FACTOR[j]
    win = np.empty((len(edges), 4), dtype=np.int64)
    for k in range(4):
        lo, hi = _BOUND[k:k+2]
        win[:, k] = lo + losses[:, lo:hi].argmin(axis=1)
    return np.take_along_axis(losses, win, axis=1), win


def _allocate(cost, extra):
    """Minimum prefix costs for every exact excess over one cluster per block."""
    n = len(cost)
    if not 0 <= extra <= 3*n:
        raise ValueError("unreachable budget")
    # The first three slots are unreachable padding. For each possible final
    # budget, gather predecessor totals for k = 1..4 in ascending order.
    pos = np.arange(extra + 1) + 3
    previous = pos[:, None] - np.arange(4)
    totals = np.full(extra + 4, np.inf)
    totals[3] = 0.
    choice = np.empty((n, extra + 1), dtype=np.int64)
    for i in range(n):
        values = totals[previous] + cost[i]
        choice[i] = values.argmin(axis=1)
        totals[3:] = values.min(axis=1)
    # First minimizer retains the smallest last k, then the predecessor's
    # own smallest last k, etc. All comparisons are exact FP64 comparisons.
    counts = np.empty(n, dtype=np.int64)
    left = extra
    for i in range(n - 1, -1, -1):
        used = choice[i, left]
        counts[i] = 1 + used
        left -= used
    assert left == 0
    return counts, float(totals[-1])


def _split48(priority):
    order = np.argsort(-priority, kind="stable")
    result = np.ones(144, dtype=np.int64)
    result[order[:48]] += 1
    return result


def _clusters(labels, edges):
    """Evaluate all layouts in one batch, keeping local labels and global IDs distinct."""
    # [layout, block, local point, local neighbor]
    same = labels[..., None] == labels[..., None, :]
    matrix = np.zeros((144, 4, 4), dtype=np.float64)
    matrix[:, _U, _V] = edges
    matrix[:, _V, _U] = edges
    sums = np.where(same, matrix, 0.).sum(axis=-1)
    medoid = np.where(same, sums[..., None, :], np.inf).argmin(axis=-1)
    is_anchor = medoid == np.arange(4)
    assert np.all(is_anchor.sum(axis=(1, 2)) == 192)
    mode, block, loc = np.nonzero(is_anchor)
    raw = _GRID[block, loc].reshape(-1, 192)
    rows = np.where(same[mode, block, loc], _GRID[block], 576)
    rows.sort(axis=1)
    rows[rows == 576] = -1
    order = raw.argsort(axis=1)
    anchors = np.take_along_axis(raw, order, axis=1)
    members = np.take_along_axis(rows.reshape(-1, 192, 4), order[..., None], axis=1)
    return anchors, members


def plans(d2, risk):
    """Independently reconstruct the five R104 layouts on the original 24×24 raster."""
    d2 = np.asarray(d2)
    risk = np.asarray(risk)
    if d2.shape != (144, 6) or d2.dtype != np.float32:
        raise ValueError("expected float32 [144,6] in order 01,02,03,12,13,23")
    if risk.shape != (576,) or risk.dtype.kind != "f":
        raise ValueError("expected floating point risk on the 576 original cells")
    if not (np.isfinite(d2).all() and np.isfinite(risk).all()) or d2.min() < 0:
        raise ValueError("nonfinite evidence or negative squared distance")
    edges = d2.astype(np.float64)
    cost, win = _local(edges)
    dp, optimum = _allocate(cost, 48)
    counts = np.stack((dp, np.roll(dp.reshape(12, 12), 6, axis=1).ravel(),
                       1 + _UNIFORM, _split48(cost[:, 0] - cost[:, 1]),
                       _split48(risk[_GRID].max(axis=1))))
    assert np.all(counts.sum(axis=1) == 192)
    index = np.arange(144), counts - 1
    labels = _WORDS[win[index]]
    # Preserve forward accumulation, including the order of the last few ULPs.
    total = np.add.accumulate(cost[index], axis=1)[:, -1]
    assert total[0] == optimum and np.all(total >= optimum)
    anchors, members = _clusters(labels, edges)
    return {name: Plan(labels[i], anchors[i], counts[i], members[i], float(total[i] / 12.))
            for i, name in enumerate(MODES)}
