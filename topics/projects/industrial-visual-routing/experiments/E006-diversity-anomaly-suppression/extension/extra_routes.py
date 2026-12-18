"""Extended E006 routing grid over the frozen per-image features."""

import numpy as np
import torch

import routes


F32 = np.float32
CELLS = routes.CELLS
BUDGET = routes.BUDGET

_GROUPS = {
    "K": (2, 4, 6, 7, 8, 9, 11, 12, 14, 16, 20, 24, 32, 64, 128, 256, 512, 1024),
    "G": (1,),
    "T": (0.5, 0.875, 0.9375, 1.0625, 1.125, 1.5),
    "I": (5, 10, 12),
    "P": (0.125, 0.25, 0.375, 0.625, 0.75, 0.875, 1),
    "W": (1.25, 1.625, 1.75, 1.875, 2),
    "L": (0.05, 0.1, 0.15, 0.25, 0.3, 0.4),
    "M": (0.625, 0.6875, 0.8125, 0.875, 0.9375),
}
GRID = {
    f"{family}_{str(value).replace('.', 'p')}": (family, value)
    for family, values in _GROUPS.items() for value in values
}
ANCHORS = {
    "D1_neighbors_10": ("K", 10),
    "D1_neighbors_5": ("K", 5),
    "AP192": ("P", 0.5),
    "AN16": ("P", 0),
    "D2_slope_1p5": ("W", 1.5),
    "B_progress_linear_max_0p2": ("L", 0.2),
    "A3_mid_weight_0p75": ("M", 0.75),
}


def _index_tensor(ids, width, x, bank, name):
    if (not isinstance(ids, torch.Tensor) or ids.shape != (CELLS, width)
            or ids.dtype != torch.int64 or ids.device != x.device):
        raise ValueError(f"{name} must be long [{CELLS},{width}] on the feature device")
    low, high = torch.aminmax(ids)
    if low.item() < 0 or high.item() >= len(bank):
        raise ValueError(f"{name} contains a bank row outside the reference library")
    return ids


def _nearest_means(x, bank, indices, requested):
    """Accumulate FP32 rows in nearest-neighbor order, as in the original D1."""
    total = torch.zeros_like(x)
    for offset in range(max(requested)):
        total.add_(bank.index_select(0, indices[:, offset]))
        count = offset + 1
        if count in requested:
            yield count, total / count


def _residual_distance(x, mean, scale):
    residual = x - scale * mean if scale != 1 else x - mean
    norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    fallback = norms < routes.EPS
    directions = torch.where(fallback, x, residual / norms.clamp_min(routes.EPS))
    similarities = routes._as_float(directions @ directions.T, (CELLS, CELLS), "residual sim")
    return F32(1) - similarities, int(fallback.sum().item())


def _rank_mix(ranks0, ranks16, weight):
    # Integer numerators preserve exact ties between ranks at sixteenth weights.
    sixteenths = round(16 * weight)
    numerator = (16 - sixteenths) * ranks0 + sixteenths * ranks16
    return numerator.astype(F32) / F32(32 * (len(ranks0) - 1))


@torch.inference_mode()
def select(*, x, bank, indices, a0, sim, a16, ref16, distinct):
    """Return choice orders and per-arm fallback counts for the grid and anchors.

    ``indices`` stores the stable global top 1024. ``distinct`` stores the top
    12 after reducing each normal image to its closest row for each query cell.
    No scoring arm changes the original row or uses labels or calibration data.
    """
    x = routes._feature_tensor(x, "x", CELLS, unit=True)
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.device != x.device or bank.shape[1] != x.shape[1] or len(bank) < 1024):
        raise ValueError("bank must hold FP32 unit rows on the feature device")
    if x.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("the frozen feature path requires TF32 disabled")
    for name, value in (("sim", sim), ("a0", a0), ("a16", a16), ("ref16", ref16)):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.device != x.device:
            raise ValueError(f"{name} must be FP32 on the feature device")
    indices = _index_tensor(indices, 1024, x, bank, "indices")
    distinct = _index_tensor(distinct, 12, x, bank, "distinct")
    gram, distance, anomaly = routes._image_scores(sim, a0)
    if gram.shape != (CELLS, CELLS):
        raise ValueError("extension uses the locked 24x24 grid")
    middle = routes._as_float(a16, (CELLS,), "block-16 anomaly")
    reference = routes._as_float(ref16, (CELLS,), "block-16 reference similarity")
    specs = {**GRID, **ANCHORS}
    names = {key: arm for arm, key in specs.items()}
    orders, diagnostics = {}, {}

    def finish(family, value, order, *, residual_fallback=0, rank_steps=0, rank_fallback=0):
        arm = names[family, value]
        orders[arm] = order
        diagnostics[arm] = {
            "small_residual_fallback_cells": residual_fallback,
            "rank_scale_fallback_steps": rank_steps,
            "rank_scale_fallback": rank_fallback,
        }

    def residual_arm(family, value, mean, scale=1):
        residual, fallback = _residual_distance(x, mean, scale)
        order, _, steps, _ = routes._trajectory(gram, distance, anomaly, k=BUDGET, residual=residual)
        finish(family, value, order, residual_fallback=fallback, rank_steps=steps)

    with torch.autocast(device_type=x.device.type, enabled=False):
        global_counts = {value for family, value in names if family == "K"}
        for count, mean in _nearest_means(x, bank, indices, global_counts):
            residual_arm("K", count, mean)
            if count == 10:
                for scale in _GROUPS["T"]:
                    residual_arm("T", scale, mean, scale)
        residual_arm("G", 1, bank.mean(dim=0))
        for count, mean in _nearest_means(x, bank, distinct, set(_GROUPS["I"])):
            residual_arm("I", count, mean)

    percentile = routes._percentile(anomaly)
    sorted_a0 = np.sort(anomaly, kind="stable")
    ranks0, ranks16 = routes._ranks_twice(anomaly), routes._ranks_twice(middle)
    for family, value in names:
        if family == "P":
            raw = middle if value == 0 else middle * (F32(1 - value) + F32(value) * reference)
            finish(family, value, routes._stable_top(raw, BUDGET))
        elif family == "W":
            weight = F32(1) + F32(value) * (percentile - F32(0.5))
            order, _, steps, _ = routes._trajectory(gram, distance, anomaly, k=BUDGET, diversity_weight=weight)
            finish(family, value, order, rank_steps=steps)
        elif family == "L":
            beta = routes._progress("linear_max", value, BUDGET)
            order = routes._trajectory(gram, distance, anomaly, k=BUDGET, beta=beta)[0]
            finish(family, value, order)
        elif family == "M":
            raw = _rank_mix(ranks0, ranks16, value)
            scaled, fallback = routes._rank_scale(raw, sorted_a0, anomaly)
            order = routes._trajectory(gram, distance, scaled, k=BUDGET)[0]
            finish(family, value, order, rank_fallback=fallback)

    return ({arm: orders[arm] for arm in specs}, {arm: diagnostics[arm] for arm in specs})
