"""E006 trajectories over wide neighbor counts and coefficient ranges."""

from numbers import Integral, Real
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import extra_routes
import routes


NEIGHBOR_LIMITS = {"D1": 4096, "A1": 18432}
COEFFICIENT_LIMITS = {"fixed": 2**30, "linear": 2**30, "lambda": 16384}


def _validated_specs(specs, bank_width):
    if not isinstance(specs, dict):
        raise ValueError("specs must be a dict of arm names to (family, value) tuples")
    validated = {}
    for arm, spec in specs.items():
        if not isinstance(arm, str) or not arm or not isinstance(spec, tuple) or len(spec) != 2:
            raise ValueError(f"invalid arm specification: {arm!r}")
        family, value = spec
        if not isinstance(family, str):
            raise ValueError(f"{arm}: invalid family")
        if family in NEIGHBOR_LIMITS:
            limit = min(bank_width, NEIGHBOR_LIMITS[family])
            if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= limit:
                raise ValueError(f"{arm}: {family} count must be an integer in [1, {limit}]")
            value = int(value)
        elif family in COEFFICIENT_LIMITS:
            limit = COEFFICIENT_LIMITS[family]
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= limit:
                raise ValueError(f"{arm}: {family} coefficient must be finite and in [0, {limit}]")
            value = float(value)
        else:
            raise ValueError(f"{arm}: unknown family {family!r}")
        validated[arm] = (family, value)
    return validated


def _validate_neighbors(x, bank, indices, dist, a0):
    shape = (routes.CELLS, len(bank))
    if (not isinstance(indices, torch.Tensor) or indices.shape != shape
            or indices.dtype != torch.int64 or indices.device != x.device):
        raise ValueError(f"indices must be int64 with shape {shape} on the feature device")
    if dist.shape != shape:
        raise ValueError(f"dist must have shape {shape}")
    low, high = torch.aminmax(indices)
    if low.item() < 0 or high.item() >= len(bank):
        raise ValueError("indices contain an out-of-range bank row")
    seen = torch.zeros_like(indices, dtype=torch.bool).scatter_(1, indices, True)
    if not seen.all().item():
        raise ValueError("indices must list every bank row once per cell")
    low, high = torch.aminmax(dist)
    if (not 0 <= low.item() <= high.item() <= 2 or not torch.equal(dist[:, 0], a0)
            or (dist[:, 1:] < dist[:, :-1]).any().item()):
        raise ValueError("dist must contain sorted clamped distances beginning with A0")
    tied = dist[:, 1:] == dist[:, :-1]
    if (tied & (indices[:, 1:] < indices[:, :-1])).any().item():
        raise ValueError("equal distances must follow the original bank row order")


@torch.inference_mode()
def select(*, x, bank, indices, dist, a0, sim, specs):
    """Return 192 picks per arm and native E006 diagnostics in specs order.

    The FP32 unit features use the E006 raster and bank row order. Pass the
    complete stable neighbor ordering and distances from features6.stable_neighbors
    with k equal to the bank width. Several arm names may refer to the same spec.
    """
    x = routes._feature_tensor(x, "x", routes.CELLS, unit=True)
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.device != x.device or bank.shape[1] != x.shape[1] or not 1 <= len(bank) <= 18432):
        raise ValueError("bank must hold 1 to 18432 FP32 unit rows on the feature device")
    if x.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("the frozen feature path requires TF32 disabled")
    for name, value in (("a0", a0), ("sim", sim), ("dist", dist)):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.device != x.device:
            raise ValueError(f"{name} must be FP32 on the feature device")
    specs = _validated_specs(specs, len(bank))
    gram, distance, anomaly = routes._image_scores(sim, a0)
    if len(anomaly) != routes.CELLS:
        raise ValueError("wide routes require the locked 24x24 grid")
    _validate_neighbors(x, bank, indices, dist, a0)

    budget = routes.BUDGET
    arms = dict.fromkeys(specs.values())
    results = {}
    d1_counts = {value for family, value in arms if family == "D1"}
    if d1_counts:
        with torch.autocast(device_type=x.device.type, enabled=False):
            for count, mean in extra_routes._nearest_means(x, bank, indices, d1_counts):
                residual, cells = extra_routes._residual_distance(x, mean, 1)
                order, _, steps, _ = routes._trajectory(
                    gram, distance, anomaly, k=budget, residual=residual,
                )
                results["D1", count] = order, {
                    "rank_scale_fallback_steps": steps,
                    "small_residual_fallback_cells": cells,
                }

    a1_counts = {value for family, value in arms if family == "A1"}
    if a1_counts:
        width = max(a1_counts)
        nearest = routes._as_float(dist[:, :width], (routes.CELLS, width), "normal distances")
        sorted_a0 = np.sort(anomaly, kind="stable")

    for family, value in arms:
        if family == "A1":
            raw, _ = routes._a_family_raw(
                family, value, a0=anomaly, nearest=nearest, layer=None, a4=None, a5=None,
            )
            scaled, fallback = routes._rank_scale(raw, sorted_a0, anomaly)
            order = routes._trajectory(gram, distance, scaled, k=budget)[0]
            results[family, value] = order, {"rank_scale_fallback": fallback}
        elif family in ("fixed", "linear"):
            if family == "fixed":
                beta = np.full(budget, value, dtype=routes.F32)
            else:
                beta = routes._progress("linear_max", value, budget)
            order, _, _, stats = routes._trajectory(
                gram, distance, anomaly, k=budget, beta=beta, penalty=True,
            )
            results[family, value] = order, {"penalty": routes._penalty_summary(stats)}
        elif family == "lambda":
            order = routes._trajectory(gram, distance, anomaly, k=budget, lam=value)[0]
            results[family, value] = order, {}

    return (
        {arm: results[spec][0] for arm, spec in specs.items()},
        {arm: results[spec][1] for arm, spec in specs.items()},
    )
