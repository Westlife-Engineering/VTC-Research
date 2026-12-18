"""Crossed E006 diversity, anomaly, weight, suppression and coverage selection."""

import ctypes
import fcntl
import hashlib
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
import torch

import routes


F32 = np.float32
CELLS = routes.CELLS
BUDGET = routes.BUDGET
COVERAGE = {"base": 0, "raw": 1, "rank": 2}
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
HERE = Path(__file__).resolve().parent
FACTORS = {
    "d": {"base", "res", "weighted"},
    "a": {"base", "mid", "ap", "fusion", "late", "norm"},
    "b": {"off", "fixed", "linear"},
    "c": set(COVERAGE),
}


def prepare_kernel():
    """Atomically cache the locked C++ source/flags in the extension build tree."""
    source = (HERE / "cross_routes.cpp").read_bytes()
    recipe = "\0".join(("g++", *FLAGS)).encode()
    fingerprint = hashlib.sha256(recipe + b"\0" + source).hexdigest()
    runtime = Path(os.environ.get("R", HERE.parents[5] / ".tmp" / "e006"))
    build = runtime / "extension" / "build"
    build.mkdir(parents=True, exist_ok=True)
    target = build / f"cross_routes-{fingerprint}.so"
    if not target.is_file():
        with (build / f"cross_routes-{fingerprint}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(prefix="cross-", dir=build) as folder:
                    snapshot = Path(folder) / "cross_routes.cpp"
                    snapshot.write_bytes(source)
                    output = Path(folder) / "cross_routes.so"
                    subprocess.run(
                        ["nice", "-n", "10", "g++", *FLAGS, str(snapshot), "-o", str(output)],
                        check=True,
                    )
                    os.replace(output, target)
    return target


@lru_cache(maxsize=1)
def _kernel():
    fn = ctypes.CDLL(str(prepare_kernel())).e006_cross_trajectory
    integer, pointer = ctypes.c_int, ctypes.c_void_p
    fn.argtypes = [
        integer, integer, pointer, pointer, pointer, pointer, ctypes.c_float, pointer,
        integer, pointer, pointer, pointer, pointer, pointer,
    ]
    fn.restype = None
    return fn


def _valid_specs(specs):
    factor_keys = {*FACTORS, "lam", "strength"}
    for name, spec in specs.items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict) or set(spec) != factor_keys:
            raise ValueError(f"invalid crossed arm specification {name!r}")
        for key, allowed in FACTORS.items():
            if not isinstance(spec[key], str) or spec[key] not in allowed:
                raise ValueError(f"{name}: invalid {key} level {spec[key]!r}")
        for key in ("lam", "strength"):
            value = spec[key]
            if (not isinstance(value, Real) or isinstance(value, bool)
                    or not math.isfinite(value) or not 0 <= value <= np.finfo(F32).max):
                raise ValueError(f"{name}: {key} must be a nonnegative finite FP32 value")


def _trajectory(
    gram, distance, a0, anomaly, *, k=BUDGET, lam, beta=None, c="base",
    residual_distance=None, diversity_weight=None, residual_sim=None,
):
    """Run the native trajectory with precomputed FP32 arrays, also used by the CPU checks."""
    side = math.isqrt(len(a0))
    if side * side != len(a0) or side < 2 or not 0 < k <= len(a0):
        raise ValueError("invalid crossed grid or trajectory budget")
    if c not in COVERAGE or (c != "base" and residual_sim is None):
        raise ValueError("residual coverage requires its directed Gram matrix")
    if residual_distance is not None and diversity_weight is not None:
        raise ValueError("residual and weighted diversity are distinct crossed levels")
    order = np.empty(k, dtype=np.int64)
    stats = np.zeros(8, dtype=np.float64)
    address = routes._address
    _kernel()(
        side, k, address(distance), address(gram), address(a0), address(anomaly), lam,
        address(beta), COVERAGE[c], address(residual_distance), address(diversity_weight),
        address(residual_sim), address(order), address(stats),
    )
    if c == "rank" and not math.isclose(stats[5], stats[6], rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("coverage rank scaling failed to conserve candidate mass")
    return order, {
        "d_fallback": int(stats[0]),
        "c_fallback": int(stats[1]),
        "sum_min": float(stats[2]),
        "sum_c": float(stats[3]),
        "sum_c0": float(stats[4]),
        "sum_candidates_c": float(stats[5]),
        "sum_candidates_c0": float(stats[6]),
        "max_step_candidate_mass_error": float(stats[7]),
    }


def _residual_profile(x, bank, indices, *, need_sim):
    first_ten = indices[:, :10]
    lo, hi = torch.aminmax(first_ten)
    if lo.item() < 0 or hi.item() >= len(bank):
        raise ValueError("nearest-neighbor index outside the bank")
    with torch.autocast(device_type=x.device.type, enabled=False):
        total = torch.zeros_like(x)
        for j in range(10):
            total.add_(bank.index_select(0, first_ten[:, j]))
        residual = x - total / 10
        norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
        fallback = norms < routes.EPS
        residual_sim = None
        if need_sim:
            direction = torch.where(fallback, x, residual / norms.clamp_min(routes.EPS))
            residual_sim = routes._as_float(direction @ direction.T, (CELLS, CELLS), "D1 residual Gram")
        raw_norm = routes._as_float(norms[:, 0], (CELLS,), "D1 residual norm")
    return raw_norm, residual_sim, int(fallback.sum().item())


def _beta_schedule(mode, value):
    if mode == "off":
        return None
    if mode == "fixed":
        return np.full(BUDGET, value, dtype=F32)
    return routes._progress("linear_max", value, BUDGET)


@torch.inference_mode()
def select(*, x, bank, indices, a0, sim, a16, ref16, a24, specs):
    """Choose 192 original IDs per supplied arm and return JSON-ready diagnostics.

    D and A rank maps preserve their original scales. Coverage rank mapping is
    recomputed for each prefix over unselected cells with positive C0. A C
    fallback counts any step where that set is empty or its raw cover is tied.
    The reported coverage sums include every step, even with suppression off.
    """
    _valid_specs(specs)
    if not specs:
        return {}, {}
    x = routes._feature_tensor(x, "x", CELLS, unit=True)
    if x.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("the frozen selector requires TF32 disabled")
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.device != x.device or bank.shape[1] != x.shape[1] or len(bank) < 10):
        raise ValueError("bank must hold FP32 unit rows on the feature device")
    if (not isinstance(indices, torch.Tensor) or indices.ndim != 2 or indices.shape[0] != CELLS
            or indices.shape[1] < 10 or indices.dtype != torch.int64 or indices.device != x.device):
        raise ValueError("indices must contain at least ten canonical nearest rows per cell")
    for name, item in (("sim", sim), ("a0", a0), ("a16", a16), ("ref16", ref16), ("a24", a24)):
        if not isinstance(item, torch.Tensor) or item.dtype != torch.float32 or item.device != x.device:
            raise ValueError(f"{name} must be FP32 on the feature device")
    gram, distance, anomaly = routes._image_scores(sim, a0)
    if gram.shape != (CELLS, CELLS):
        raise ValueError("crossed selection uses the locked 24x24 grid")

    need_d = {spec["d"] for spec in specs.values()}
    need_a = {spec["a"] for spec in specs.values()}
    need_c = {spec["c"] for spec in specs.values()}
    need_residual_sim = "res" in need_d or bool(need_c - {"base"})
    norms = residual_sim = residual_distance = diversity_weight = None
    near_zero = 0
    if need_residual_sim or "norm" in need_a:
        norms, residual_sim, near_zero = _residual_profile(x, bank, indices, need_sim=need_residual_sim)
    if "res" in need_d:
        residual_distance = F32(1) - residual_sim
    if "weighted" in need_d:
        diversity_weight = F32(1) + F32(1.5) * (routes._percentile(anomaly) - F32(0.5))

    mid = routes._as_float(a16, (CELLS,), "block-16 anomaly")
    reference = routes._as_float(ref16, (CELLS,), "block-16 reference similarity")
    late = routes._as_float(a24, (CELLS,), "block-24 anomaly")
    anomalies = {
        "mid": mid,
        "ap": mid * (F32(0.5) + F32(0.5) * reference),
        "fusion": routes._a3_raw(anomaly, mid, 0.75),
        "late": late,
        "norm": norms,
    }
    sorted_a0 = np.sort(anomaly, kind="stable")
    scaled = {mode: routes._rank_scale(anomalies[mode], sorted_a0, anomaly) for mode in need_a - {"base"}}
    scaled["base"] = (anomaly, 0)
    orders, diagnostics = {}, {}
    schedules = {}
    for name, spec in specs.items():
        d, a, c = spec["d"], spec["a"], spec["c"]
        schedule = spec["b"], spec["strength"]
        if schedule not in schedules:
            schedules[schedule] = _beta_schedule(*schedule)
        order, trace = _trajectory(
            gram, distance, anomaly, scaled[a][0], lam=spec["lam"], beta=schedules[schedule], c=c,
            residual_distance=residual_distance if d == "res" else None,
            diversity_weight=diversity_weight if d == "weighted" else None, residual_sim=residual_sim,
        )
        trace["a_fallback"] = scaled[a][1]
        trace["small_residual_fallback_cells"] = near_zero if d == "res" or a == "norm" or c != "base" else 0
        orders[name], diagnostics[name] = order, trace
    return orders, diagnostics
