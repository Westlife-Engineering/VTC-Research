"""D107. Two distinct layer-16 peaks under fixed spatial constraints, NumPy only."""
from __future__ import annotations

import numpy as np


_ID = np.arange(576, dtype=np.int64)
_Y, _X = divmod(_ID, 24)
DEGREE = 4 - ((_Y == 0) | (_Y == 23)).astype(int) - ((_X == 0) | (_X == 23))
DEGREE.flags.writeable = False
_STRATA = tuple(_ID[DEGREE == k] for k in (2, 3, 4))
_U = np.r_[_ID[_X < 23], _ID[_Y < 23]]
_V = np.r_[_ID[_X < 23] + 1, _ID[_Y < 23] + 24]
_LEFT, _RIGHT = np.triu_indices(6, 1)


def _integer(v, minimum):
    if (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
            or v < minimum):
        raise ValueError(f"expected integer >= {minimum}")
    return int(v)


def permutations(n, seed=42):
    """Return [n,576] source indices. One row defines new_field = field[row]."""
    rng = np.random.Generator(np.random.PCG64(_integer(seed, 0)))
    result = np.empty((_integer(n, 0), 576), dtype=np.int64)
    for row in result:
        for ids in _STRATA:
            row[ids] = rng.permutation(ids)
    return result


def _checked(perm):
    if perm is None:
        return np.empty((0, 576), dtype=np.int64)
    a = np.asarray(perm)
    if a.shape == (576,):
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != 576 or a.dtype.kind not in "iu":
        raise ValueError("expected integer source indices [P,576]")
    if not np.all(np.sort(a, axis=1) == _ID):
        raise ValueError("permutation must cover every source index exactly once")
    a = np.asarray(a, dtype=np.int64, order="C")
    if not np.all(DEGREE[a] == DEGREE):
        raise ValueError("permutation crosses vertex degrees")
    return a


def _input(d):
    d = np.asarray(d)
    if d.dtype != np.float32:
        raise ValueError("expected original FP32 field")
    if d.shape in ((576,), (24, 24)):
        d = d[None]
    if d.shape[1:] not in ((576,), (24, 24)) or not len(d):
        raise ValueError("expected one or more 24 by 24 fields")
    if not (np.isfinite(d).all() and 0 <= d.min() <= d.max() <= 2):
        raise ValueError("invalid cosine distance")
    return d.reshape(len(d), 576)


def _edges(x):
    """Edge max on a raster or batch of rasters. Input already in FP64."""
    y = x.reshape(x.shape[:-1] + (24, 24))
    h = (y[..., :, :-1] + y[..., :, 1:]).max(axis=(-2, -1))
    v = (y[..., :-1, :] + y[..., 1:, :]).max(axis=(-2, -1))
    return np.maximum(h, v) * 0.5


def _is_top(a, b, peaks):
    # Explicit value comparisons also work when distinct pairs have the same
    # rounded binary64 sum. A tie for second place can span many grid cells.
    largest, second = peaks[:, 1:2], peaks[:, :1]
    return ((a == largest) & (b == second)) | ((b == largest) & (a == second))


def _other(x, peaks):
    # Each endpoint excludes at most 5 cells including itself. Replace either
    # endpoint outside the top six by a feasible one from inside, without loss.
    # This preserves both optimality and the existence of a tied top-pair witness.
    best = np.argpartition(x, -6, axis=1)[:, -6:]
    i, j = best[:, _LEFT], best[:, _RIGHT]
    allowed = np.abs(_Y[i] - _Y[j]) + np.abs(_X[i] - _X[j]) > 1
    a = np.take_along_axis(x, i, axis=1)
    b = np.take_along_axis(x, j, axis=1)
    value = np.where(allowed, a + b, -np.inf).max(axis=1) * 0.5
    return value, (allowed & _is_top(a, b, peaks)).any(axis=1)


def evaluate(d, perm=None, *, block=256, perm_block=16):
    """Return [N] scores/flags and [N,P] random scores/flags, even for N=1.

    d is an original FP32 [N,576] or [N,24,24] layer-16 distance field.
    Permutations are fixed inputs shared across observations, never generated
    from their scores. Without permutations the two random arrays have P=0.
    """
    d, perm = _input(d), _checked(perm)
    block, perm_block = _integer(block, 1), _integer(perm_block, 1)
    n, p = len(d), len(perm)
    base, adjacent, nonadjacent = (np.empty(n, dtype=np.float64) for _ in range(3))
    top_adjacent, top_nonadjacent = (np.empty(n, dtype=bool) for _ in range(2))
    random = np.empty((n, p), dtype=np.float64)
    for start in range(0, n, block):
        rows = slice(start, start + block)
        # Match early_fields._maps and early_fields.score.peaks exactly.
        x = np.asarray(d[rows], dtype=np.float64, order="C")
        peaks = np.partition(x, -2, axis=-1)[..., -2:]
        base[rows] = peaks.mean(-1)
        adjacent[rows] = _edges(x)
        top_adjacent[rows] = _is_top(x[:, _U], x[:, _V], peaks).any(axis=1)
        nonadjacent[rows], top_nonadjacent[rows] = _other(x, peaks)
        for first in range(0, p, perm_block):
            cols = slice(first, first + perm_block)
            random[rows, cols] = _edges(np.take(x, perm[cols], axis=1))

    if not (np.all(np.maximum(adjacent, nonadjacent) == base)
            and np.all(top_adjacent | top_nonadjacent)
            and np.all(~top_adjacent | (adjacent == base))
            and np.all(~top_nonadjacent | (nonadjacent == base))
            and np.all(random <= base[:, None])):
        raise ArithmeticError("inconsistent constrained two-peak scores")
    return dict(d16=base, adjacent=adjacent, nonadjacent=nonadjacent, random=random,
                changed=adjacent < base, nonadjacent_changed=nonadjacent < base,
                random_changed=random < base[:, None],
                top_adjacent=top_adjacent, top_nonadjacent=top_nonadjacent)
