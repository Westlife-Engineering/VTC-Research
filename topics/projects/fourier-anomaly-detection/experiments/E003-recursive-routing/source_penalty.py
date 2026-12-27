"""R76. Source-dependent penalties in the R12 distance convention."""
from __future__ import annotations

import ctypes as ct
from functools import cache
import hashlib
import operator
import os
import subprocess
import sys

import numpy as np

from control import E, R, sha


SO = R / "build/source_penalty_v1.so"
CPP = E / "source_penalty.cpp"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
ARMS = ["source", "peak", "target", "frozen", "rotate"]
MODES = ARMS + ["joint", "joint_frozen"]
FROZEN = ("frozen", "joint_frozen")
_FLOAT = ("score", "proposal", "source_d", "nearest", "nearest_cost", "active_d", "offset")
_INT = ("cap", "source", "source_step", "farther", "affected")
_DOUBLE = ("discount", "decrease")
_FINAL = ("final", "joint_final")


def build():
    SO.parent.mkdir(parents=True, exist_ok=True)
    tmp = SO.with_name(f".{SO.name}.{os.getpid()}")
    try:
        subprocess.run(["g++", *FLAGS, f'-DPENALTY_SHA="{sha(CPP)}"', str(CPP), "-o", str(tmp)],
                       check=True)
        os.replace(tmp, SO)
    finally:
        tmp.unlink(missing_ok=True)
    print(SO, sha(SO))


@cache
def native():
    lib = ct.CDLL(str(SO))
    lib.penalty_source.argtypes = []
    lib.penalty_source.restype = ct.c_char_p
    if lib.penalty_source().decode() != sha(CPP):
        raise RuntimeError("source_penalty.cpp changed since --build")
    f, j, i, d = [np.ctypeslib.ndpointer(dtype=t, flags=("C_CONTIGUOUS", "ALIGNED"))
                  for t in (np.float32, np.int64, np.int32, np.float64)]
    lib.penalty_select.argtypes = [ct.c_int]*3 + [f, f, j, f, i, d, f]
    lib.penalty_select.restype = ct.c_int
    return lib


def _inputs(a, gram, k, mode):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("boolean budget")
    k = operator.index(k)
    a, g = np.asarray(a), np.asarray(gram)
    n = a.size
    if (not 1 <= k <= n <= 576 or not isinstance(mode, str) or mode not in MODES
            or a.shape != (n,) or g.shape != (n, n)
            or a.dtype != np.float32 or g.dtype != np.float32):
        raise ValueError("expected FP32 A, square FP32 Gram, valid budget and mode")
    if not (0 <= a.min() <= a.max() <= 2 and np.isfinite(g).all()):
        raise ValueError("expected finite A in [0,2] and finite Gram")
    return np.require(a, requirements=["C", "A"]), np.require(g, requirements=["C", "A"]), k


def _kernel(a, g, k, mode, schedule=None):
    n = len(a)
    order = np.empty(k, np.int64)
    buffers = (np.empty((len(_FLOAT), k), np.float32), np.empty((len(_INT), k), np.int32),
               np.empty((len(_DOUBLE), k), np.float64), np.empty((len(_FINAL), n), np.float32))
    if mode == "rotate":
        buffers[0][-1, :-1] = schedule
    rc = native().penalty_select(n, k, MODES.index(mode), a, g, order, *buffers)
    if rc:
        raise RuntimeError(f"source penalty selector failed ({rc})")
    data = {}
    for names, buf in zip((_FLOAT, _INT, _DOUBLE, _FINAL), buffers, strict=True):
        data.update(zip(names, buf, strict=True))
    data["offset"] = data["offset"][:-1]
    return order, data


def _oracle(a, g, k, mode, schedule=None):
    """Recompute each eligible prefix from scratch with FP32 NumPy distance and subtraction."""
    d = np.float32(1) - np.clip(g, np.float32(-1), np.float32(1))
    order = np.empty(k, np.int64)
    data = {key: np.full(k, -1, np.float32) for key in _FLOAT}
    data.update({key: np.zeros(k, np.int32) for key in _INT})
    data.update({key: np.zeros(k, np.float64) for key in _DOUBLE})
    data["cap"][0] = data["source"][0] = -1
    offsets = data["offset"] = data["offset"][:-1]
    if mode == "rotate":
        offsets[:] = schedule
    used = np.zeros(len(a), bool)
    ids = np.arange(len(a))
    u = a
    for t in range(k):
        if t:
            rows = d[order[:t]]
            active = rows[:1] if mode in FROZEN else rows
            costs = active-a if mode == "target" else active-offsets[:len(active), None]
            tight = costs.argmin(axis=0)
            proposed = costs[tight, ids]
            previous = u
            u = np.where(proposed < a, proposed, a)
            hit = (u < previous) & ~used
            data["affected"][t-1] = hit.sum()
            if hit.any():
                change = previous[hit].astype(np.float64)-u[hit].astype(np.float64)
                data["decrease"][t-1] = np.add.accumulate(change)[-1]
        p = order[t] = np.argmax(np.where(used, np.float32(-np.inf), u))
        used[p] = True
        data["score"][t] = u[p]
        if t:
            j = tight[p]
            raw = active[:, p].min()
            lowest = costs[active[:, p] == raw, p].min()
            data["cap"][t] = 1 if proposed[p] < a[p] else (0 if proposed[p] == a[p] else -1)
            data["proposal"][t] = proposed[p]
            data["source"][t] = order[j]
            data["source_step"][t] = j+1
            data["source_d"][t] = active[j, p]
            data["nearest"][t] = rows[:, p].min()
            data["active_d"][t] = raw
            data["nearest_cost"][t] = lowest
            data["farther"][t] = proposed[p] < a[p] and active[j, p] > raw and proposed[p] < lowest
            data["discount"][t] = float(min(raw, a[p])) - float(u[p])
        if t+1 < k and (not t or mode not in FROZEN):
            if mode in ("source", "frozen"):
                offsets[t] = a[p]
            elif mode == "peak":
                offsets[t] = a[order[0]]
            elif mode in ("joint", "joint_frozen"):
                offsets[t] = 0
    data["final"] = np.where(used, np.float32(0), u)
    nearest = d[order].min(axis=0)
    data["joint_final"] = np.where(used, np.float32(0), np.where(nearest < a, nearest, a))
    return order, data


def _sha(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.tobytes(order="C"))
    return h.hexdigest()


def _summary(a, mode, order, data):
    k = len(order)
    score, cap, remaining = data["score"], data["cap"][1:], data["final"]
    tail = int(np.count_nonzero(score <= 0))
    keys = _FLOAT + _INT + _DOUBLE + _FINAL
    if (not np.all(score[1:] <= score[:-1]) or len(np.unique(order)) != k
            or not np.all(remaining[order] == 0) or (tail and np.any(remaining > 0))):
        raise RuntimeError("inconsistent source penalty trajectory")
    return dict(
        steps=min(2, k) if mode in FROZEN else k, source_steps=k if mode == "rotate" else 0,
        a_lt_d=int((cap < 0).sum()), a_eq_d=int((cap == 0).sum()), a_gt_d=int((cap > 0).sum()),
        farther=int(data["farther"].sum()), discounted=int((data["discount"] > 0).sum()),
        discount_sum=float(data["discount"].sum()),
        nonpositive=tail, negative=int((score < 0).sum()),
        first_nonpositive=k-tail+1 if tail else None,
        first_score=float(score[0]), last_score=float(score[-1]), nonincreasing=True,
        affected=int(data["affected"].sum()), decrease=float(data["decrease"].sum()),
        final_cost=float(remaining.sum(dtype=np.float64)),
        joint_cost=float(data["joint_final"].sum(dtype=np.float64)),
        remaining_positive=int((remaining > 0).sum()),
        trace_sha=_sha(order, *(data[key] for key in keys)),
        offset_sha=_sha(a if mode == "target" else data["offset"]), final_sha=_sha(remaining),
    )


def trace(a, gram, k, mode, *, oracle=False):
    """Return int64 order, JSON summary and per-step NumPy arrays, including both terminal costs."""
    a, g, k = _inputs(a, gram, k, mode)
    run = _oracle if oracle else _kernel
    schedule = None
    if mode == "rotate":
        parent, _ = run(a, g, k, "source")
        # Keep the first offset fixed. Rotate the remainder left by half its length.
        offsets = a[parent[:-1]]
        schedule = offsets.copy()
        m = len(offsets[1:])//2
        if oracle:
            schedule[1:] = np.roll(offsets[1:], -m)
        else:
            schedule[1:] = np.concatenate((offsets[1+m:], offsets[1:1+m]))
    order, data = run(a, g, k, mode, schedule)
    return order, _summary(a, mode, order, data), data


def select(a, gram, k, mode):
    """Compiled selector. Rotation runs the same-budget source selector internally."""
    return trace(a, gram, k, mode)[:2]


def reference(a, gram, k, mode):
    """Independent NumPy full-prefix audit, with no shared library dependency."""
    return trace(a, gram, k, mode, oracle=True)[:2]


if __name__ == "__main__":
    if sys.argv[1:] != ["--build"]:
        raise SystemExit("usage: source_penalty.py --build")
    build()
