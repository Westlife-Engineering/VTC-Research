"""D81. Paired exchanges at the D77 vote boundary and residual direction geometry."""
from __future__ import annotations

import hashlib
import json
import operator

import numpy as np
import torch


PAIRS = (("origin", "reverse"), ("balanced", "opposite"),
         ("donors", "complement"), ("west", "east"))
METHODS = tuple(name for pair in PAIRS for name in pair)
SEED = 42
CHUNK = 256
EPS = 1.e-8
K = 10


def _digest(tag, sid, local=None):
    data = json.dumps([SEED, "D81", tag, sid, local], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).digest()


def _size(v):
    if isinstance(v, (bool, np.bool_)) or operator.index(v) <= 0:
        raise ValueError("positive integer size required")
    return operator.index(v)


def plans(origin, reverse, votes, ids, cells, side):
    """Return eight ascending absolute int64 selections for an even number of donors."""
    cells, side = _size(cells), _size(side)
    n = len(ids)
    total = n*cells
    if (n < 2 or n % 2 or cells != side*side or
            not all(isinstance(s, str) and s for s in ids) or len(set(ids)) != n):
        raise ValueError("require even distinct donor IDs and a square grid")
    for x in (origin, reverse, votes):
        if not (isinstance(x, np.ndarray) and x.dtype == np.int64 and x.ndim == 1):
            raise ValueError("expected one-dimensional int64 arrays")
    if len(votes) != total or np.any(votes < 0):
        raise ValueError("invalid vote table")
    if len(origin) != len(reverse) or not 0 < len(origin) <= total or len(origin) % n:
        raise ValueError("inconsistent budget")
    for p in (origin, reverse):
        if p[0] < 0 or p[-1] >= total or np.any(p[1:] <= p[:-1]):
            raise ValueError("positions must be ascending unique absolute rows")

    quota = len(origin)//n
    donors = sorted(ids, key=lambda sid: (_digest("donor", sid), sid))
    use_origin = frozenset(donors[:n//2])
    out = {m: np.empty((n, quota), dtype=np.int64) for m in METHODS}
    for d, sid in enumerate(ids):
        offset = d*cells
        v = votes[offset:offset+cells]
        sl = slice(d*quota, (d+1)*quota)
        o, r = origin[sl]-offset, reverse[sl]-offset
        # Reproduce both stable vote (not distance) tie-breakers independently.
        low = np.argsort(-v, kind="stable")[:quota]
        high = cells-1-np.argsort(-v[::-1], kind="stable")[:quota]
        if not (np.array_equal(np.sort(low), o) and np.array_equal(np.sort(high), r)):
            raise ValueError("inputs are not the D77 ascending/descending vote-quota parents")
        left, right = set(o.tolist()), set(r.tolist())
        shared = left & right
        lo, hi = left-shared, right-shared
        width = quota-len(shared)
        assert len(lo) == len(hi) == width
        pool = lo | hi
        assert len(pool) == 2*width and len({int(v[i]) for i in pool}) <= 1

        u = sorted(lo, key=lambda i: (_digest("origin", sid, i), i))
        w = sorted(hi, key=lambda i: (_digest("reverse", sid, i), i))
        first = _digest("first", sid)[0] & 1
        balanced = {a if j % 2 == first else b for j, (a, b) in enumerate(zip(u, w, strict=True))}
        assert abs(len(balanced & lo)-len(balanced & hi)) <= 1
        assert all((a in balanced) != (b in balanced) for a, b in zip(u, w, strict=True))
        by_column = sorted(pool, key=lambda i: (i % side, _digest("column", sid, i), i))
        west = set(by_column[:width])
        if width:
            assert max(i % side for i in west) <= min(i % side for i in pool-west)
        first_arms = (lo, balanced, lo if sid in use_origin else hi, west)
        expected = np.sort(v[o])
        for (a, b), chosen in zip(PAIRS, first_arms, strict=True):
            other = pool-chosen
            assert chosen <= pool and len(chosen) == len(other) == width
            for arm, diff in ((a, chosen), (b, other)):
                local = np.asarray(sorted(shared | diff), dtype=np.int64)
                assert len(local) == quota and np.array_equal(np.sort(v[local]), expected)
                out[arm][d] = offset+local
            assert np.array_equal(np.sort(np.r_[out[a][d], out[b][d]]),
                                  np.sort(np.r_[o, r])+offset)
            assert len(lo-chosen)+len(lo-other) == width
    result = {k: x.ravel() for k, x in out.items()}
    assert np.array_equal(origin, result["origin"]) and np.array_equal(reverse, result["reverse"])
    assert all(p.size == len(origin) and np.all(p[1:] > p[:-1]) for p in result.values())
    return result


def _residual(x, q, idx):
    # Match vote_bank.direct's order of additions and scalar multiply exactly.
    ids = torch.from_numpy(idx.astype(np.int64, order="C", copy=False))
    v = torch.zeros_like(q)
    for j in range(K):
        v.add_(x.index_select(0, ids[:, j]))
    v.mul_(-1./K).add_(q)
    norm = torch.linalg.vector_norm(v, dim=1)
    bad = norm < EPS
    v[bad] = q[bad]
    return v, norm, bad


@torch.no_grad()
def decomposition(x, full, ix):
    """CPU FP64 direction loss and parallel/orthogonal perturbation terms per query."""
    if not (isinstance(x, np.ndarray) and x.ndim == 2 and x.dtype == np.float64
            and len(x) and x.shape[1] and all(s >= 0 for s in x.strides)):
        raise ValueError("expected a nonempty FP64 feature matrix with nonnegative strides")
    n = len(x)
    for k in (full, ix):
        if not (isinstance(k, np.ndarray) and k.dtype == np.int32 and k.shape == (n, K)
                and k.min() >= 0 and k.max() < n):
            raise ValueError("expected valid absolute int32 [rows,10] neighbor identities")
    features = torch.from_numpy(x)
    out = {k: np.empty(n, dtype=np.float64) for k in ("err", "a", "b", "norm")}
    out["bad"] = np.empty(n, dtype=bool)
    with torch.autocast("cpu", enabled=False):
        for start in range(0, n, CHUNK):
            sl = slice(start, start+CHUNK)
            q = features[sl]
            raw, norm, f_bad = _residual(features, q, full[sl])
            short, new_norm, i_bad = _residual(features, q, ix[sl])
            bad = f_bad | i_bad
            e = raw/torch.linalg.vector_norm(raw, dim=1, keepdim=True)
            z = short/torch.linalg.vector_norm(short, dim=1, keepdim=True)
            err = 1.-(z*e).sum(1).clamp(-1., 1.)
            if not bool(torch.isfinite(err).all()):
                raise ValueError("undefined direction after fallback or nonfinite features")
            out["err"][sl] = err.numpy()
            out["norm"][sl] = norm.numpy()
            out["bad"][sl] = bad.numpy()
            a = torch.full_like(norm, float("nan"))
            b = torch.full_like(norm, float("nan"))
            valid = ~bad
            if bool(valid.any()):
                ref = e[valid]
                delta = (short[valid]-raw[valid])/norm[valid, None]
                a0 = (ref*delta).sum(1)
                b0 = (delta-ref*a0[:, None]).square().sum(1)
                a[valid], b[valid] = a0, b0
                # Subtracting two near-equal terms in 1+a can lose precision
                # when the shortened residual is tiny compared to the full one.
                y = 1.+a0
                predicted = 1.-y/torch.sqrt(y.square()+b0)
                tol = 1.e-12+64*torch.finfo(torch.float64).eps*(norm[valid]/new_norm[valid])
                if not bool((torch.abs(predicted-err[valid]) <= tol).all()):
                    raise ArithmeticError("direction loss identity failed")
            out["a"][sl] = a.numpy()
            out["b"][sl] = b.numpy()
    return out
