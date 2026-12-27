"""R83. Exchange only the first different LF decision, then continue under each original rule."""
import ctypes as ct
from functools import cache

import numpy as np

from control import R


SO = R/"build/divergence_v1.so"
N, K = 576, 192
F = np.float32


@cache
def native():
    lib = ct.CDLL(str(SO))
    f, j, i, d = [np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))
                  for t in (F, np.int64, np.int32, np.float64)]
    lib.divergence_compare.argtypes = [f]*5 + [j]*4 + [i, d]
    lib.divergence_compare.restype = ct.c_int
    lib.divergence_cross.argtypes = [f]*5 + [j]*4
    lib.divergence_cross.restype = ct.c_int
    return lib


def _order(x):
    if (not isinstance(x, np.ndarray) or x.dtype != np.int64 or x.shape != (K,)
            or x.min() < 0 or x.max() >= N or np.unique(x).size != K):
        raise ValueError("expected a distinct zero-based int64[192] LF order")
    return np.require(x, requirements=["C", "A"])


def _inputs(gram, a, full, alt, order0, order1):
    for x, shape in ((gram, (N, N)), (a, (N,)), (full, (N, N)), (alt, (N, N))):
        if (not isinstance(x, np.ndarray) or x.shape != shape or x.dtype != F
                or not x.flags.c_contiguous or not x.flags.aligned or not np.isfinite(x).all()):
            raise ValueError(f"expected a finite contiguous FP32 array of shape {shape}")
    if not 0 <= a.min() <= a.max() <= 2:
        raise ValueError("A outside [0,2]")
    return _order(order0), _order(order1)


def _stats(original, changed, first, *, oracle):
    """Prefix set differences, counting each displaced original cell once."""
    if oracle:
        left, right = set(), set()
        counts = []
        for x, y in zip(original, changed, strict=True):
            left.add(x)
            right.add(y)
            counts.append(len(left-right))
        diff = np.asarray(counts)
    else:
        # A shared row first counts at the later of its two arrival times.
        rank = np.full(N, K)
        rank[changed] = np.arange(K)
        meet = np.maximum(np.arange(K), rank[original])
        diff = np.arange(1, K+1) - np.bincount(meet, minlength=K+1)[:K].cumsum()
    rejoin = 0
    if first:
        assert np.all(diff[:first-1] == 0) and diff[first-1] == 1
        positions = np.flatnonzero(diff[first:] == 0)
        if positions.size:
            rejoin = first+1+int(positions[0])
            assert np.array_equal(original[rejoin:], changed[rejoin:]), "LF diverged after rejoining"
    else:
        assert np.array_equal(original, changed)
    return dict(rejoin=rejoin, max_diff=int(diff.max()), final_diff=int(diff[-1]))


def _result(order0, order1, alt_once, full_once, first, ranks, gaps, *, oracle):
    mismatch = np.flatnonzero(order0 != order1)
    assert first == (int(mismatch[0])+1 if mismatch.size else 0)
    diag = dict(first=first, full_winner=int(order0[first-1]) if first else -1,
                alt_winner=int(order1[first-1]) if first else -1)
    for key, original, other, changed, rank, gap in (
            ("alt_once", order0, order1, alt_once, ranks[0], gaps[0]),
            ("full_once", order1, order0, full_once, ranks[1], gaps[1])):
        _order(changed)
        if first:
            assert np.array_equal(changed[:first], other[:first])
            assert np.isfinite(gap) and gap >= 0 and 2 <= rank <= N-first+1
            assert gap != 0 or original[first-1] < changed[first-1]
        else:
            assert rank == gap == 0
        stats = _stats(original, changed, first, oracle=oracle)
        stats.update(rank=int(rank), gap=float(gap))
        diag.update({key+"_"+name: value for name, value in stats.items()})
    return alt_once, full_once, diag


def _route(g, a, residual, *, force=0, replacement=-1, fixed=None):
    """NumPy witness. Rebuild directed minima and the rank map at every step."""
    d, r = F(1)-g, F(1)-residual
    np.fill_diagonal(d, np.inf)
    np.fill_diagonal(r, np.inf)
    y, x = np.divmod(np.arange(N), 24)
    cover = np.zeros(N, dtype=F)
    active = np.ones(N, dtype=bool)
    selected, proposals = [], []
    rank, gap = 0, 0.
    for step in range(1, K+1):
        ids = np.flatnonzero(active)
        b = (d[selected] if selected else d).min(axis=0)[ids]
        z = (r[selected] if selected else r).min(axis=0)[ids]
        if np.any(z != z[0]):
            # Each surviving cell gets an ordinary distance at its residual rank.
            b[np.lexsort((ids, z))] = np.sort(b)
        scores = b + F(2)*np.maximum(F(0), a[ids]-F(.1)*cover[ids])
        chosen = int(ids[scores.argmax()])
        proposals.append(chosen)
        if fixed is not None:
            assert not force
            chosen = int(fixed[step-1])
            assert active[chosen]
        if step == force:
            priority = ids[np.lexsort((ids, -scores))]
            assert priority[0] == chosen and chosen != replacement and active[replacement]
            rank = int(np.flatnonzero(priority == replacement)[0])+1
            gap = float(scores.max())-float(scores[np.searchsorted(ids, replacement)])
            chosen = replacement
        active[chosen] = False
        selected.append(chosen)
        near = active & (np.abs(y-y[chosen]) <= 1) & (np.abs(x-x[chosen]) <= 1)
        gain = np.maximum(F(0), g[chosen, near])*a[chosen]
        cover[near] = np.maximum(cover[near], gain)
    return np.asarray(selected if fixed is None else proposals, dtype=np.int64), rank, gap


def reference(gram, a, full, alt, order0, order1):
    """Reconstruct both natural orders and forced continuations without loading C++."""
    order0, order1 = _inputs(gram, a, full, alt, order0, order1)
    for r, order in ((full, order0), (alt, order1)):
        if not np.array_equal(_route(gram, a, r)[0], order):
            raise ValueError("natural LF order does not match the supplied residual")
    mismatch = np.flatnonzero(order0 != order1)
    if not mismatch.size:
        return _result(order0, order1, order0.copy(), order1.copy(), 0, (0, 0), (0., 0.), oracle=True)
    t = int(mismatch[0])
    changed0, r0, g0 = _route(gram, a, full, force=t+1, replacement=int(order1[t]))
    changed1, r1, g1 = _route(gram, a, alt, force=t+1, replacement=int(order0[t]))
    return _result(order0, order1, changed0, changed1, t+1, (r0, r1), (g0, g1), oracle=True)


def compare(gram, a, full, alt, order0, order1, verify=False):
    """Return (alt_once, full_once, diag). alt_once continues with full, full_once with alt."""
    if type(verify) is not bool:
        raise ValueError("verify must be a boolean")
    order0, order1 = _inputs(gram, a, full, alt, order0, order1)
    changed0, changed1 = np.empty(K, np.int64), np.empty(K, np.int64)
    flags, gaps = np.empty(3, np.int32), np.empty(2, np.float64)
    status = native().divergence_compare(F(1)-gram, gram, a, F(1)-full, F(1)-alt, order0, order1,
                                         changed0, changed1, flags, gaps)
    if status in (-3, -4):
        raise ValueError("natural LF order or replacement is inconsistent with its inputs")
    if status:
        raise RuntimeError(f"divergence_compare failed ({status})")
    out = _result(order0, order1, changed0, changed1, int(flags[0]), flags[1:], gaps, oracle=False)
    if verify:
        ref0, ref1, stats = reference(gram, a, full, alt, order0, order1)
        np.testing.assert_array_equal(changed0, ref0)
        np.testing.assert_array_equal(changed1, ref1)
        assert stats == out[2], (stats, out[2])
    return out


def cross(gram, a, full, alt, order0, order1, verify=False):
    """Score with the other rule on each fixed native prefix. Repeated proposals count again."""
    if type(verify) is not bool:
        raise ValueError("verify must be a boolean")
    order0, order1 = _inputs(gram, a, full, alt, order0, order1)
    q0, q1 = np.empty(K, np.int64), np.empty(K, np.int64)
    status = native().divergence_cross(F(1)-gram, gram, a, F(1)-full, F(1)-alt, order0, order1, q0, q1)
    if status in (-3, -4):
        raise ValueError("natural LF order is inconsistent with its inputs")
    if status:
        raise RuntimeError(f"divergence_cross failed ({status})")
    mismatch = np.flatnonzero(order0 != order1)
    prefix = int(mismatch[0]) if mismatch.size else K
    result = {}
    for key, parent, other, residual, proposed in (("full", order0, order1, alt, q0),
                                                    ("alt", order1, order0, full, q1)):
        assert proposed.min() >= 0 and proposed.max() < N
        arrival = np.full(N, K)
        arrival[parent] = np.arange(K)
        assert np.all(arrival[proposed] >= np.arange(K))
        assert np.array_equal(proposed[:prefix], parent[:prefix])
        if prefix < K:
            assert proposed[prefix] == other[prefix] != parent[prefix]
        if verify:
            witness = _route(gram, a, residual, fixed=parent)[0]
            np.testing.assert_array_equal(witness, proposed)
        changes = int(np.count_nonzero(parent != proposed))
        outside = int(np.count_nonzero(arrival[proposed] == K))
        assert 0 <= outside <= changes <= K-prefix
        result[key+"_changes"] = changes
        result[key+"_outside"] = outside
    return result
