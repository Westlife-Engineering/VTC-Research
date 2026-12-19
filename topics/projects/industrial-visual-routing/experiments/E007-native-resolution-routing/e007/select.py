"""Nine fixed selections on an H x W cell grid, ported from E006 routes.py and cross_routes.py."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import ENDPOINTS, HERE, R, sha256_bytes

F32 = np.float32
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
BASE, RANK = 0, 2  # coverage modes: original neighbourhood coverage, residual rank coverage
FIXED_BETA = F32(0.1)
LINEAR_END = 0.2


def prepare_kernel():
    """Build the single-threaded selector once per source revision and return its path."""
    code = (HERE / "kernel.cpp").read_bytes()
    tag = hashlib.sha256(code + " ".join(FLAGS).encode()).hexdigest()[:20]
    cache = R / "build"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"e007-select-{tag}.so"
    if not target.is_file():
        with (cache / f"e007-select-{tag}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as work:
                    snapshot = Path(work) / "kernel.cpp"
                    snapshot.write_bytes(code)
                    built = Path(work) / "select.so"
                    subprocess.run(["nice", "-n", "10", "g++", *FLAGS, str(snapshot), "-o", str(built)],
                                   check=True)
                    os.replace(built, target)
    return target


@lru_cache(maxsize=1)
def _kernel():
    fn = ctypes.CDLL(str(prepare_kernel())).e007_trajectory
    integer, pointer = ctypes.c_int, ctypes.c_void_p
    fn.argtypes = [integer, integer, integer, pointer, pointer, pointer, pointer, ctypes.c_float,
                   pointer, integer, pointer, pointer, pointer, pointer]
    fn.restype = None
    return fn


def _address(value):
    if value is None:
        return None
    return np.ascontiguousarray(value, dtype=F32).ctypes.data


def image_scores(sim, a0):
    """Raw FP32 Gram matrix and clamped cosine distances; E006 routes._image_scores."""
    shape = sim.shape
    n = shape[0]
    assert len(shape) == 2 and shape[0] == shape[1] == len(a0) and n >= 4, "sim must be square"
    gram = np.ascontiguousarray(sim, dtype=F32)
    anomaly = np.ascontiguousarray(a0, dtype=F32)
    assert np.isfinite(gram).all() and np.isfinite(anomaly).all(), "nonfinite scores"
    assert not np.any((anomaly < 0) | (anomaly > 2)), "a0 must be clamped cosine distance"
    return gram, F32(1) - gram, anomaly


def trajectory(height, width, distance, gram, anomaly, *, k, lam, beta=None, coverage=BASE,
               residual_distance=None, residual_sim=None):
    """Greedy picks in priority order; return the order and the E006 diagnostic counters."""
    n = height * width
    assert height * width == len(anomaly) and 0 < k <= n, "invalid grid or trajectory budget"
    if coverage != BASE:
        assert residual_sim is not None, "rank coverage requires its directed Gram matrix"
    order = np.empty(k, dtype=np.int64)
    stats = np.zeros(8, dtype=np.float64)
    _kernel()(
        height, width, k, _address(distance), _address(gram), _address(anomaly), _address(anomaly),
        lam, _address(beta), coverage, _address(residual_distance), _address(residual_sim),
        order.ctypes.data, stats.ctypes.data,
    )
    if coverage == RANK and not math.isclose(stats[5], stats[6], rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("coverage rank scaling failed to conserve candidate mass")
    return order, {
        "d_fallback": int(stats[0]),
        "c_fallback": int(stats[1]),
        "sum_min": float(stats[2]),
        "sum_c": float(stats[3]),
        "sum_c0": float(stats[4]),
        "max_step_candidate_mass_error": float(stats[7]),
    }


def stable_top(scores, n):
    return np.argsort(-scores, kind="stable")[:n]


def rank_scale(raw, original_sorted, original):
    """Give the proposed map the original scale, rank by rank; constant maps fall back."""
    if np.all(raw == raw[0]):
        return original, 1
    order = np.argsort(raw, kind="stable")
    mapped = np.empty_like(original)
    mapped[order] = original_sorted
    return mapped, 0


def linear_beta(k, end=LINEAR_END):
    """E006 routes._progress('linear_max', end, k): 0 at the first pick, end at the last."""
    u = np.arange(k, dtype=np.float64) / (k - 1)
    return (end * u).astype(F32)


def select_all(gram, distance, anomaly, residual_sim, layer16, reference16, a5, shape, k, *, lam_a5=4.0):
    """Return pick orders (length k, raster cell ids) for the nine endpoints and diagnostics."""
    height, width = shape
    residual_distance = F32(1) - np.ascontiguousarray(residual_sim, dtype=F32)
    residual_distance.setflags(write=False)
    gram = np.ascontiguousarray(gram, dtype=F32)
    gram.setflags(write=False)
    out, trace = {}, {}
    fixed = np.full(k, FIXED_BETA, dtype=F32)
    plans = {
        "X_RO_2_LR": dict(lam=2.0, beta=linear_beta(k), coverage=RANK, residual=True),
        "X_RO_2_FO": dict(lam=2.0, beta=fixed, coverage=BASE, residual=True),
        "X_OO_8_FR": dict(lam=8.0, beta=fixed, coverage=RANK, residual=False),
        "X_OO_8_FO": dict(lam=8.0, beta=fixed, coverage=BASE, residual=False),
    }
    for name, plan in plans.items():
        out[name], trace[name] = trajectory(
            height, width, distance, gram, anomaly, k=k, lam=plan["lam"], beta=plan["beta"],
            coverage=plan["coverage"],
            residual_distance=residual_distance if plan["residual"] else None,
            residual_sim=residual_sim,
        )
    original_sorted = np.sort(anomaly, kind="stable")
    for name, side in (("A5_side_3", 3), ("A5_side_5", 5)):
        scaled, fallback = rank_scale(np.asarray(a5[side], dtype=F32), original_sorted, anomaly)
        out[name], trace[name] = trajectory(height, width, distance, gram, scaled, k=k, lam=lam_a5)
        trace[name]["rank_scale_fallback"] = fallback
    ap = np.asarray(layer16, dtype=F32) * (F32(0.5) + F32(0.5) * np.asarray(reference16, dtype=F32))
    out["AP192"] = stable_top(ap, k)
    trace["AP192"] = {}
    out["ST"], trace["ST"] = trajectory(height, width, distance, gram, anomaly, k=k, lam=4.0)
    out["AN"] = stable_top(anomaly, k)
    trace["AN"] = {}
    assert tuple(out) == ENDPOINTS
    for name in ENDPOINTS:
        order = out[name]
        assert len(order) == k and len(np.unique(order)) == k and 0 <= order.min() and order.max() < height * width, name
    return out, trace


def divergence(fr_order, fo_order):
    """x(j) = j - |first j FR picks ∩ first j FO picks| for j = 1..k (E006 cc_features.swaps)."""
    k = len(fr_order)
    assert len(fo_order) == k, "paired orders"
    fr_rank = np.full(k if False else int(max(fr_order.max(), fo_order.max())) + 1, k, dtype=np.int64)
    fo_rank = fr_rank.copy()
    fr_rank[fr_order] = fo_rank[fo_order] = np.arange(k, dtype=np.int64)
    joint = np.bincount(np.maximum(fr_rank, fo_rank), minlength=k + 1).cumsum()
    return np.arange(1, k + 1, dtype=np.int64) - joint[:k]


def kernel_sha():
    return sha256_bytes((HERE / "kernel.cpp").read_bytes() + " ".join(FLAGS).encode())
