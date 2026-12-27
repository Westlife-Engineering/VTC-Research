"""R73. FP64 span, strongest single line, and first-line-only selectors."""
from __future__ import annotations

import ctypes as ct
from functools import cache
import operator
import os
import subprocess
import sys

import numpy as np

from control import E, R, sha

SO = R/"build/pivot_core_v1.so"
CPP = E/"pivot_core.cpp"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
TAU = 64.0 * float(np.finfo(np.float32).eps)
MODES = ("span", "line", "frozen")
WEIGHTS = ("a", "one")


def build():
    SO.parent.mkdir(parents=True, exist_ok=True)
    tmp = SO.with_name(f".{SO.name}.{os.getpid()}")
    try:
        subprocess.run(["g++", *FLAGS, f'-DPIVOT_SHA="{sha(CPP)}"', str(CPP), "-o", str(tmp)], check=True)
        os.replace(tmp, SO)
    finally:
        tmp.unlink(missing_ok=True)
    print(SO, sha(SO))


@cache
def native():
    lib = ct.CDLL(str(SO))
    lib.pivot_source.argtypes = []
    lib.pivot_source.restype = ct.c_char_p
    if lib.pivot_source().decode() != sha(CPP):
        raise RuntimeError("pivot_core.cpp changed since --build")
    f, d, i, j = [np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))
                  for t in (np.float32, np.float64, np.int32, np.int64)]
    lib.pivot_select.argtypes = [ct.c_int]*4+[f, f, j, d, d, i, d, d]
    lib.pivot_select.restype = ct.c_int
    return lib


def _inputs(a, gram, k, mode, weight):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("boolean budget")
    k = operator.index(k)
    a, gram = np.asarray(a), np.asarray(gram)
    n = a.size
    if (not 1 <= k <= n <= 576 or mode not in MODES or weight not in WEIGHTS
            or a.shape != (n,) or gram.shape != (n, n)
            or a.dtype != np.float32 or gram.dtype != np.float32):
        raise ValueError("expected FP32 A, square FP32 Gram, valid budget, mode and weight")
    if not (0 <= a.min() <= a.max() <= 2 and np.isfinite(gram).all() and np.all(gram.diagonal() > 0)):
        raise ValueError("expected finite A in [0,2], finite Gram and positive diagonal")
    return np.require(a, requirements=["C", "A"]), np.require(gram, requirements=["C", "A"]), k


def _trace(mode, order, score, novelty, active, remaining, extrema):
    k = len(order)
    tail = int(np.count_nonzero(score[1:] == 0))
    length = k-tail
    reason = None
    if tail:
        reason = "weight" if active[length] else ("rank" if mode == "span" else "coverage")
    assert len(np.unique(order)) == k and np.all(remaining[order] == 0)
    assert np.all(score >= 0) and np.all(np.diff(score) <= 0) and np.all(np.diff(active) <= 0)
    return order, dict(steps=min(2, k) if mode == "frozen" else k,
                       rank=length if mode == "span" else None, fallback_steps=tail,
                       fallback_reason=reason, first_fallback=length+1 if tail else None,
                       zero_score_steps=int(np.count_nonzero(score == 0)), min_raw=float(extrema[0]),
                       max_raw=float(extrema[1]), max_abs_corr=float(extrema[2]),
                       score=score.tolist(), novelty=novelty.tolist(), active=active.tolist(),
                       final_novelty=remaining.tolist())


def select(a, gram, k, mode, *, weight="a"):
    """Return int64 priority order and numeric diagnostics. Public indices are zero-based."""
    a, gram, k = _inputs(a, gram, k, mode, weight)
    n = len(a)
    order = np.empty(k, np.int64)
    score, novelty = np.empty((2, k), dtype=np.float64)
    active = np.empty(k, np.int32)
    final = np.empty(n, np.float64)
    bounds = np.empty(3, np.float64)
    rc = native().pivot_select(n, k, MODES.index(mode), WEIGHTS.index(weight),
                               a, gram, order, score, novelty, active, final, bounds)
    if rc:
        errors = {2: "invalid input diagonal", 3: "squared correlation exceeds 1+tau",
                  5: "invalid Cholesky pivot", 6: "projection energy outside tolerance",
                  7: "large off-diagonal at rank exhaustion"}
        if rc in errors:
            raise ValueError(errors[rc])
        raise RuntimeError(f"pivot selector failed ({rc})")
    return _trace(mode, order, score, novelty, active, final, bounds)


def normalized(gram):
    """FP64 reference definition of B. All subsequent matrix operations use this B."""
    g = np.asarray(gram, dtype=np.float64)
    diag = g.diagonal()
    b = ((g+g.T)*.5)/np.sqrt(np.outer(diag, diag))
    np.fill_diagonal(b, 1.)
    if not np.isfinite(b).all() or np.any(b*b > 1.+TAU):
        raise ValueError("invalid normalized correlation")
    return b


def _subtract(initial, contributions):
    # Restore every prefix from its starting value, in increasing pivot order.
    return np.subtract.accumulate(np.vstack((initial, contributions)), axis=0)[-1]


def reference(a, gram, k, mode, *, weight="a"):
    """Independent NumPy prefix replay on the actual rounded Gram, for small audits."""
    a, gram, k = _inputs(a, gram, k, mode, weight)
    n = len(a)
    b = normalized(gram)
    w = a.astype(np.float64) if weight == "a" else np.ones(n)
    off = b.copy()
    np.fill_diagonal(off, 0.)
    bounds = [1., 1., np.abs(off).max()]
    chosen = np.empty(k, np.int64)
    score, novelty = np.zeros((2, k), dtype=np.float64)
    active = np.empty(k, np.int32)
    available = np.ones(n, bool)
    columns = np.zeros((k, n), dtype=np.float64)
    left = np.ones(n)
    for t in range(k):
        options = np.flatnonzero(available)
        active[t] = np.count_nonzero(left[options] > 0.)
        objective = w[options]*left[options]
        p = chosen[t] = a.argmax() if not t else options[objective.argmax()]
        available[p] = False
        novelty[t] = left[p]
        score[t] = w[p]*left[p]
        left[p] = 0.
        if t and (score[t] == 0. or mode == "frozen"):
            continue
        ix = np.flatnonzero(available)
        if not len(ix):
            continue
        if mode == "span":
            past = columns[:t]
            terms = past[:, ix]*past[:, p:p+1]
            column = _subtract(b[ix, p], terms)
            columns[t, ix] = column/np.sqrt(novelty[t])
            # Independent rebuild from the unit diagonal, including tiny discarded values.
            factors = columns[:t+1, ix]
            raw = _subtract(np.ones(len(ix)), factors*factors)
        else:
            rays = b[np.ix_(chosen[:t+1], ix)]
            raw = 1.-(rays*rays).max(axis=0)
        if not np.isfinite(raw).all() or raw.min() < -TAU or raw.max() > 1.+TAU:
            raise ValueError("projection energy outside tolerance")
        bounds[0] = min(bounds[0], raw.min())
        bounds[1] = max(bounds[1], raw.max())
        left[ix] = np.where(raw <= TAU, 0., np.minimum(raw, 1.))
        if mode == "span" and not np.any(left[ix]):
            residual = b[np.ix_(ix, ix)]
            for col in columns[:t+1, ix]:
                residual -= np.outer(col, col)
            if np.max(np.abs(residual)) > 2*TAU:
                raise ValueError("large off-diagonal at rank exhaustion")
    return _trace(mode, chosen, score, novelty, active, left, bounds)


if __name__ == "__main__":
    if sys.argv[1:] != ["--build"]:
        raise SystemExit("usage: pivot_core.py --build")
    build()
