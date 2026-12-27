"""R104. Exact 2x2 partitions and fixed-budget allocation on the 24x24 raster."""
from itertools import combinations, product
from typing import NamedTuple

import numpy as np


MODES = ("dp", "shift", "uniform", "gain")
PAIRS = tuple(combinations(range(4), 2))
_BLOCK = np.arange(144, dtype=np.int64)
CELLS = (48*(_BLOCK//12)+2*(_BLOCK%12))[:, None]+np.array([0, 1, 24, 25], np.int64)
_C = np.arange(4, dtype=np.int64)
_I, _J = np.asarray(PAIRS).T


class Local(NamedTuple):
    cost12: np.ndarray       # [m,4], column j corresponds to j+1 clusters
    labels: np.ndarray       # [m,4,4], final axis is the local raster

    @property
    def losses(self):
        return self.cost12/12.


class Plan(NamedTuple):
    counts: np.ndarray       # [144]
    labels: np.ndarray       # [144,4], zero-based local restricted growth strings
    cluster: np.ndarray      # [576], original raster -> index in anchors
    anchors: np.ndarray      # [k], strictly increasing original raster IDs
    members: np.ndarray      # [k,4], increasing original IDs followed by -1
    sizes: np.ndarray        # [k]
    loss: float
    losses: np.ndarray       # [144], one SSE per macrocell


def _table():
    # Lexicographic within each k. For any pair in S, 12/|S| is an integer.
    groups = [[] for _ in range(4)]
    for s in product(range(4), repeat=4):
        if s[0] == 0 and all(s[i] <= 1+max(s[:i]) for i in range(1, 4)):
            groups[max(s)].append(s)
    assert list(map(len, groups)) == [1, 7, 6, 1]
    strings = [s for group in groups for s in group]
    weights = [[12//s.count(s[i]) if s[i] == s[j] else 0 for i, j in PAIRS]
               for s in strings]
    return np.asarray(strings, np.int64), np.asarray(weights, np.float64)


_STRINGS, _WEIGHTS = _table()
for _array in (_BLOCK, CELLS, _C, _I, _J, _STRINGS, _WEIGHTS):
    _array.flags.writeable = False


def _input(d2, *, grid):
    d = np.asarray(d2)
    if (d.ndim != 2 or d.shape[1] != 6 or not len(d) or (grid and len(d) != 144)
            or d.dtype != np.float32 or not np.isfinite(d).all() or d.min() < 0):
        raise ValueError("expected nonnegative finite FP32 squared distances in PAIRS order")
    return np.ascontiguousarray(d, dtype=np.float64)


def _local(d):
    # Explicit pair order, no BLAS reduction or distance recomputation.
    values = d[:, :1]*_WEIGHTS[:, 0]
    for j in range(1, 6):
        values += d[:, j:j+1]*_WEIGHTS[:, j]
    best = np.empty((len(d), 4), np.int64)
    best[:, 0], best[:, 3] = 0, 14
    best[:, 1] = 1+values[:, 1:8].argmin(axis=1)
    best[:, 2] = 8+values[:, 8:14].argmin(axis=1)
    return Local(np.take_along_axis(values, best, axis=1), _STRINGS[best])


def local(d2):
    """Solve the four local problems for each row of FP32 d2[m,6]."""
    return _local(_input(d2, grid=False))


def _budget(k, n):
    if (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not n <= int(k) <= 4*n):
        raise ValueError("integer budget must allow 1..4 clusters per macrocell")
    return int(k)


def allocate(cost, k=192):
    """Return counts in forward block order. Pass Local.cost12 to match solve()."""
    cost = np.asarray(cost)
    if (cost.ndim != 2 or cost.shape[1] != 4 or not len(cost) or cost.dtype != np.float64
            or not np.isfinite(cost).all() or cost.min() < 0):
        raise ValueError("expected nonnegative finite FP64 cost[m,4]")
    n = len(cost)
    extra = _budget(k, n)-n
    if extra in (0, 3*n):
        return np.full(n, 1+extra//n, np.int64)
    # Column j=0..3 of candidates[e] spends j extra slots on the current block.
    # The three leading infinities stand for impossible negative budgets.
    prev = np.full(extra+4, np.inf)
    prev[3] = 0
    source = np.lib.stride_tricks.sliding_window_view(prev, 4)[:, ::-1]
    candidates = np.empty(source.shape, np.float64)
    back = np.empty((n, extra+1), np.intp)
    for b, row in enumerate(cost):
        np.add(source, row, out=candidates)
        np.argmin(candidates, axis=1, out=back[b])  # first minimum = smallest current k
        np.min(candidates, axis=1, out=prev[3:])
    if not np.isfinite(prev[-1]):
        raise ArithmeticError("unreachable or overflowing allocation")
    counts = np.empty(n, np.int64)
    for b in range(n-1, -1, -1):
        j = back[b, extra]
        counts[b] = j+1
        extra -= j
    assert extra == 0
    return counts


def _distances(d):
    matrix = np.zeros((144, 4, 4), np.float64)
    matrix[:, _I, _J] = matrix[:, _J, _I] = d
    return matrix


def _pack(distances, opt, counts):
    labels = opt.labels[_BLOCK, counts-1]
    sse12 = opt.cost12[_BLOCK, counts-1]
    # For fixed S, nearest to its unnormalised mean minimizes sum_j in S d2(i,j).
    same = labels[:, :, None] == labels[:, None, :]
    sums = (distances*same).sum(axis=2)
    membership = labels[:, None, :] == _C[None, :, None]
    winners = np.where(membership, sums[:, None, :], np.inf).argmin(axis=2)
    live = _C < counts[:, None]
    anchors = np.take_along_axis(CELLS, winners, axis=1)[live]
    sort = anchors.argsort()
    anchors = anchors[sort]
    members = np.where(membership, CELLS[:, None, :], 576)[live][sort]
    members.sort(axis=1)
    sizes = (members < 576).sum(axis=1, dtype=np.int64)
    valid = members < 576
    members[~valid] = -1
    cluster = np.empty(576, np.int64)
    cluster[members[valid]] = np.repeat(np.arange(len(anchors), dtype=np.int64), sizes)
    # Preserve the same left-to-right FP64 addition as in the DP.
    loss = float(np.cumsum(sse12)[-1]/12.)
    return Plan(counts, labels, cluster, anchors, members, sizes, loss, sse12/12.)


def given(d2, counts):
    """Re-optimize each block subject to externally fixed counts in raster order."""
    d = _input(d2, grid=True)
    c = np.asarray(counts)
    if c.shape != (144,) or c.dtype.kind not in "iu" or c.min() < 1 or c.max() > 4:
        raise ValueError("expected 144 integral counts, each in 1..4")
    return _pack(_distances(d), _local(d), c.astype(np.int64))


def solve(d2, k=192, modes=MODES):
    """Share the local optima and DP across the requested allocation controls."""
    d = _input(d2, grid=True)
    k = _budget(k, 144)
    modes = tuple(modes)
    if (not modes or any(not isinstance(m, str) or m not in MODES for m in modes)
            or len(set(modes)) != len(modes) or ("uniform" in modes and k != 192)
            or ("gain" in modes and k > 288)):
        raise ValueError("invalid modes or budget for the requested controls")
    opt = _local(d)
    matrix = _distances(d)
    if "dp" in modes or "shift" in modes:
        dp = allocate(opt.cost12, k)
    result = {}
    for name in modes:
        if name == "dp":
            c = dp
        elif name == "shift":
            c = np.roll(dp.reshape(12, 12), 6, axis=1).ravel()
        elif name == "uniform":
            c = 1+((_BLOCK//12+_BLOCK%12) % 3 == 0).astype(np.int64)
        else:
            benefit = opt.cost12[:, 0]-opt.cost12[:, 1]
            c = np.ones(144, np.int64)
            c[np.argsort(-benefit, kind="stable")[:k-144]] = 2
        result[name] = _pack(matrix, opt, c)
    return result


def select(d2, mode="dp", k=192):
    return solve(d2, k=k, modes=(mode,))[mode]
