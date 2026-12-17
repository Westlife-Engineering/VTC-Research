"""E006 row selection from already computed, raster-ordered feature inputs."""

import csv
import ctypes
import fcntl
import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn import functional as F


SIDE = 24
CELLS = SIDE * SIDE
BUDGET = 192
EPS = 1e-8
F32 = np.float32
HERE = Path(__file__).resolve().parent
KERNEL_FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off")
OLD_ARMS = ("ST", "DY", "AN", "V", "D")
REGIONS = ("corner", "edge", "interior")


@dataclass(frozen=True)
class RoutesResult:
    orders: dict[str, np.ndarray]
    anomalies: dict[str, np.ndarray]
    anomaly_keys: dict[str, str]
    diagnostics: dict[str, dict]


@lru_cache(maxsize=1)
def _matrix():
    with (HERE / "matrix.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    new_rows = {row["id"]: row for row in rows if row["source"] == "new"}
    if (len(rows) != 59 or len(new_rows) != 54
            or {row["id"] for row in rows if row["source"] == "reuse_if_verified"} != set(OLD_ARMS)):
        raise ValueError("unexpected E006 matrix")
    return new_rows


def prepare_kernel():
    """Build the single-threaded selector once per source revision and return its path."""
    source = HERE / "routes.cpp"
    code = source.read_bytes()
    tag = hashlib.sha256(code + " ".join(KERNEL_FLAGS).encode()).hexdigest()[:20]
    cache = HERE.parents[4] / ".tmp" / "e006" / "route_tmp"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"routes-{tag}.so"
    if not target.is_file():
        with (cache / f"routes-{tag}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.is_file():
                with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as work:
                    snapshot = Path(work) / "routes.cpp"
                    snapshot.write_bytes(code)
                    built = Path(work) / "routes.so"
                    subprocess.run(
                        ["nice", "-n", "10", "g++", *KERNEL_FLAGS, str(snapshot), "-o", str(built)],
                        check=True,
                    )
                    os.replace(built, target)
    return target


@lru_cache(maxsize=1)
def _kernel():
    function = ctypes.CDLL(str(prepare_kernel())).e006_trajectory
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    function.argtypes = [
        integer, integer, pointer, pointer, pointer, ctypes.c_float, pointer, integer,
        pointer, pointer, pointer, pointer, integer, integer, pointer, pointer, pointer,
    ]
    function.restype = integer
    return function


def _as_float(value, shape, label):
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            raise ValueError(f"{label} must be floating point")
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    elif not isinstance(value, np.ndarray) or value.dtype.kind != "f":
        raise ValueError(f"{label} must be a floating tensor or array")
    result = np.ascontiguousarray(value, dtype=F32)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{label} must be finite with shape {shape}")
    return result


def _feature_tensor(x, label, rows, *, ndim=2, unit=False):
    if (not isinstance(x, torch.Tensor) or x.ndim != ndim or x.shape[0] != rows
            or not x.shape[-1] or not x.is_floating_point() or (unit and x.dtype != torch.float32)):
        raise ValueError(f"invalid {label} feature tensor")
    return x


def _stable_top(scores, n):
    return np.argsort(-scores, kind="stable")[:n]


def _ranks_twice(scores):
    """Twice the zero-based average rank, so equal weighted ranks can stay tied."""
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    boundaries = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(scores)]
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.repeat(starts + stops - 1, stops - starts)
    return ranks


def _percentile(scores):
    return _ranks_twice(scores).astype(F32) / F32(2 * (len(scores) - 1))


def _rank_mix(a, b, weight):
    # The frozen weights are multiples of one quarter. Compare exact rank numerators.
    quarter = round(4 * weight)
    if quarter not in range(5) or weight != quarter / 4:
        raise ValueError("rank weight is outside the frozen grid")
    numerators = (4 - quarter) * _ranks_twice(a) + quarter * _ranks_twice(b)
    return numerators.astype(F32) / F32(8 * (len(a) - 1))


def _a3_raw(a0, a16, weight):
    if weight == 0:
        return a0
    if weight == 1:
        return a16
    return _rank_mix(a0, a16, weight)


def _rank_scale(raw, original_sorted, original):
    if np.all(raw == raw[0]):
        return original, 1
    order = np.argsort(raw, kind="stable")
    mapped = np.empty_like(original)
    mapped[order] = original_sorted
    return mapped, 0


def _progress(parameter, value, k):
    # Construct the analytical schedule in FP64, then round the beta used per step once.
    u = np.arange(k, dtype=np.float64) / (k - 1)
    if parameter == "linear_max":
        return (value * u).astype(F32)
    if parameter == "power_mean025":
        power = u ** value
        return (0.25 * power / power.mean()).astype(F32)
    raise ValueError(f"unknown beta schedule {parameter}")


def _address(value):
    return None if value is None else value.ctypes.data


def _trajectory(
    sim, distance, anomaly, *, k, lam=4.0, candidates=None, residual=None, diversity_weight=None,
    beta=None, high=None, local_count=0, forced_first=-1, penalty=False,
):
    n = len(anomaly)
    if candidates is None:
        candidates = np.arange(n, dtype=np.int64)
    if not 0 < k <= len(candidates):
        raise ValueError("trajectory budget exceeds its candidate count")
    candidates = np.ascontiguousarray(candidates, dtype=np.int64)
    order = np.empty(k, dtype=np.int64)
    pivots = np.empty(k, dtype=F32)
    stats = np.zeros((2, 3, 5), dtype=np.float64) if penalty else None
    fallbacks = _kernel()(
        math.isqrt(n), k, _address(distance), _address(sim), _address(anomaly), lam,
        _address(candidates), len(candidates), _address(residual), _address(diversity_weight),
        _address(beta), _address(high), local_count, forced_first, _address(order), _address(pivots),
        _address(stats),
    )
    return order, pivots, int(fallbacks), stats


def _penalty_summary(stats):
    result = {}
    for population, regions in zip(("candidates", "selected"), stats):
        summaries = {}
        for region, values in zip(REGIONS, regions):
            count, deduction, adjusted, capped, floored = values
            summaries[region] = {
                "count": int(count),
                "deduction_sum": 4.0 * float(deduction),
                "deducted_count": int(adjusted),
                "deducted_rate": float(adjusted / count) if count else None,
                "beta_at_one_count": int(capped),
                "anomaly_floored_count": int(floored),
                "beta_at_one_rate": float(capped / count) if count else None,
                "anomaly_floored_rate": float(floored / count) if count else None,
            }
        result[population] = summaries
    return result


def _image_scores(sim, a0):
    shape = sim.shape if isinstance(sim, (np.ndarray, torch.Tensor)) else ()
    if len(shape) != 2 or shape[0] != shape[1] or math.isqrt(shape[0]) ** 2 != shape[0] or shape[0] < 4:
        raise ValueError("sim must describe a square grid of at least 2 by 2")
    gram = _as_float(sim, shape, "sim")
    anomaly = _as_float(a0, (shape[0],), "a0")
    if np.any((anomaly < 0) | (anomaly > 2)):
        raise ValueError("a0 must be clamped cosine distance")
    # The diagonal is excluded by the candidate loop. Keep E005's raw Gram arithmetic.
    return gram, F32(1) - gram, anomaly


def select_e005(*, sim, a0, methods=OLD_ARMS, lam=4.0, k=BUDGET):
    """Reproduce E005 trajectories on the exact supplied E005 A0 and Gram matrix."""
    gram, distance, anomaly = _image_scores(sim, a0)
    n = len(anomaly)
    if type(k) is not int or not 0 < k <= n or not math.isfinite(lam) or lam < 0:
        raise ValueError("invalid E005 trajectory budget or lambda")
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    if len(set(methods)) != len(methods) or set(methods) - set(OLD_ARMS):
        raise ValueError("unknown or repeated E005 arm")
    result = {}
    for method in methods:
        if method == "D":
            result[method] = np.arange(n, dtype=np.int64)
        elif method == "AN":
            result[method] = _stable_top(anomaly, k)
        else:
            a = np.zeros_like(anomaly) if method == "V" else anomaly
            beta = np.ones(k, dtype=F32) if method == "DY" else None
            result[method] = _trajectory(gram, distance, a, k=k, lam=lam, beta=beta)[0]
    return result


def _difference(left, right):
    mismatch = np.flatnonzero(left != right)
    return {
        "overlap": int(len(np.intersect1d(left, right, assume_unique=True))),
        "first_divergence_step": int(mismatch[0]) if len(mismatch) else None,
    }


def check_mmr_equivalence(*, sim, a0, k=BUDGET):
    """Compare the MMR rewrite on ST's fixed prefix, including numerical ties."""
    gram, distance, anomaly = _image_scores(sim, a0)
    order, pivots, _, _ = _trajectory(gram, distance, anomaly, k=k)
    if k < 2:
        raise ValueError("MMR equivalence needs at least one pick after the first")
    active = np.ones(len(anomaly), dtype=bool)
    full_similarity = np.full(len(anomaly), -np.inf, dtype=F32)
    active[order[0]] = False
    np.maximum(full_similarity, gram[order[0]], out=full_similarity)
    mismatches = []
    st_tie_steps = 0
    fp32_tie_steps = 0
    scaled_tie_steps = 0
    alternate_disagreements = 0
    for t in range(1, k):
        ids = np.flatnonzero(active)
        visual = full_similarity[ids]
        raw = anomaly[ids]
        # Five times the MMR expression, with no approximated decimal coefficients.
        scaled_mmr = 4.0 * raw.astype(np.float64) - visual.astype(np.float64)
        mmr32 = F32(0.8) * raw - F32(0.2) * visual
        st32 = (F32(1) - visual) + F32(4) * raw
        best32_idx = int(np.argmax(mmr32))
        best64_idx = int(np.argmax(scaled_mmr))
        st_idx = int(np.argmax(st32))
        if ids[st_idx] != order[t] or st32[st_idx] != pivots[t]:
            raise AssertionError("E005 priority differs from explicit ST arithmetic")
        st_ties = int(np.count_nonzero(st32 == st32[st_idx]))
        mmr32_ties = int(np.count_nonzero(mmr32 == mmr32[best32_idx]))
        scaled_ties = int(np.count_nonzero(scaled_mmr == scaled_mmr[best64_idx]))
        st_tie_steps += int(st_ties > 1)
        fp32_tie_steps += int(mmr32_ties > 1)
        scaled_tie_steps += int(scaled_ties > 1)
        alternate_disagreements += int(ids[best32_idx] != ids[best64_idx])
        if ids[best32_idx] != order[t] or ids[best64_idx] != order[t]:
            mismatches.append({
                "step": t,
                "st": int(order[t]),
                "mmr_fp32": int(ids[best32_idx]),
                "mmr_scaled_fp64": int(ids[best64_idx]),
                "st_fp32_winning_ties": st_ties,
                "mmr_fp32_winning_ties": mmr32_ties,
                "scaled_fp64_winning_ties": scaled_ties,
                "scaled_fp64_gap": float(scaled_mmr[best64_idx] - scaled_mmr[st_idx]),
            })
        active[order[t]] = False
        np.maximum(full_similarity, gram[order[t]], out=full_similarity)
    return {
        "first_pick": int(order[0]),
        "steps_checked": k - 1,
        "st_fp32_tie_steps": st_tie_steps,
        "mmr_fp32_tie_steps": fp32_tie_steps,
        "scaled_fp64_tie_steps": scaled_tie_steps,
        "mmr_fp32_vs_scaled_fp64_disagreements": alternate_disagreements,
        "mismatches": mismatches,
    }


def _d1_distances(unit, bank, indices, counts, nearest_distances=None):
    unit = _feature_tensor(unit, "unit_merger", CELLS, unit=True)
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.shape[1] != unit.shape[1] or bank.device != unit.device or len(bank) < 20):
        raise ValueError("unit_bank must hold FP32 normal rows on the merger device")
    if isinstance(indices, torch.Tensor):
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("nn_indices must contain integers")
        indices = indices.detach().cpu().numpy()
    if (not isinstance(indices, np.ndarray) or indices.dtype.kind not in "iu"
            or indices.shape != (CELLS, 20) or indices.min() < 0 or indices.max() >= len(bank)
            or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)):
        raise ValueError("invalid or repeated nearest-normal row indices")
    if nearest_distances is not None:
        tied = nearest_distances[:, 1:] == nearest_distances[:, :-1]
        if np.any(tied & (indices[:, 1:] < indices[:, :-1])):
            raise ValueError("equal normal distances must follow the original bank row order")
    nearest = torch.as_tensor(indices[:, :max(counts)].copy(), device=unit.device, dtype=torch.long)
    results = {}
    with torch.autocast(device_type=unit.device.type, enabled=False):
        # Accumulate in nearest-neighbor order and avoid materializing [576,k,H].
        total = torch.zeros_like(unit)
        for offset in range(nearest.shape[1]):
            total.add_(bank.index_select(0, nearest[:, offset]))
            count = offset + 1
            if count in counts:
                residual = unit - total / count
                norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
                fallback = norms < EPS
                direction = torch.where(fallback, unit, residual / norms.clamp_min(EPS))
                similarities = _as_float(direction @ direction.T, (CELLS, CELLS), "residual sim")
                results[count] = (F32(1) - similarities, int(fallback.sum().item()))
    return results


def _sets_scores(merger, first_merger):
    query = _feature_tensor(merger, "merger", CELLS)
    reference = _feature_tensor(first_merger, "first_merger", CELLS)
    if query.shape != reference.shape or query.device != reference.device:
        raise ValueError("SETS-VLM query and reference must align on one device")
    score = (query.float() - reference.float()).abs().sum(dim=1)
    return _as_float(score, (CELLS,), "SETS-VLM scores")


def _center_distances(rows, center):
    norm = torch.linalg.vector_norm(center)
    similarity = (rows @ (center / norm.clamp_min(EPS))).clamp(-1, 1)
    return 1.0 - similarity, bool((norm < EPS).item())


def _trimmed_scores(rows):
    with torch.autocast(device_type=rows.device.type, enabled=False):
        initial, near_zero_initial = _center_distances(rows, rows.mean(dim=0))
        initial = _as_float(initial, (len(rows),), "ADoRe initial distances")
        trimmed = _stable_top(initial, len(rows) // 5)
        keep = np.ones(len(rows), dtype=bool)
        keep[trimmed] = False
        keep = torch.as_tensor(np.flatnonzero(keep), device=rows.device)
        center = rows.index_select(0, keep).mean(dim=0)
        distances, near_zero_trimmed = _center_distances(rows, center)
    raw = _as_float(distances, (len(rows),), "ADoRe trimmed distances")
    _, multiplicities = np.unique(raw, return_counts=True)
    tied_count = int(multiplicities[multiplicities > 1].sum())
    return raw, {
        "near_zero_initial_center": near_zero_initial,
        "near_zero_trimmed_center": near_zero_trimmed,
        "trimmed_count": int(len(trimmed)),
        "tied_count": tied_count,
        "tied_rate": tied_count / len(rows),
    }


def _adore_middle(patches):
    patches = _feature_tensor(patches, "patches16", CELLS, ndim=3)
    if patches.shape[1] != 4:
        raise ValueError("patches16 must have four patches per merger cell")
    units = F.normalize(patches.float(), dim=-1, eps=EPS)
    return F.normalize(units.mean(dim=1), dim=1, eps=EPS)


def _keep_grid_order(anomaly, side, k):
    if side % 2 or not (side * side // 4 <= k <= side * side):
        raise ValueError("KeepAD requires complete 2x2 blocks and room for their representatives")
    raster = np.arange(side * side).reshape(side, side)
    blocks = raster.reshape(side // 2, 2, side // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    representatives = blocks[np.arange(len(blocks)), anomaly[blocks].argmax(axis=1)]
    ranked = _stable_top(anomaly, len(anomaly))
    in_blocks = np.zeros(len(anomaly), dtype=bool)
    in_blocks[representatives] = True
    return np.r_[ranked[in_blocks[ranked]], ranked[~in_blocks[ranked]][:k - len(blocks)]]


def _interleave(high, low, q, k):
    high_steps = np.arange(1, k + 1) * q // k
    take_high = high_steps != np.r_[0, high_steps[:-1]]
    order = np.empty(k, dtype=np.int64)
    order[take_high] = high[:q]
    order[~take_high] = low[:k - q]
    return order


def _a_family_raw(family, value, *, a0, nearest, layer, a4, a5):
    if family == "A1":
        return nearest[:, :value].mean(axis=1, dtype=F32), f"a1_k{value}"
    if family == "A2":
        return layer[value], f"a2_block{value}"
    if family == "A3":
        return _a3_raw(a0, layer[16], value), f"a3_weight{value}"
    if family == "A4":
        return _as_float(a4[value], (CELLS,), f"A4 rank {value}"), f"a4_rank{value}"
    if family == "A5":
        return _as_float(a5[value], (CELLS,), f"A5 side {value}"), f"a5_side{value}"
    raise ValueError(f"unknown anomaly family {family}")


def _known_control_maps(config_ids, *, merger, first_merger, unit_merger, layer,
                        reference16, patches16):
    scores = {}
    diagnostics = {}
    if "AN16" in config_ids:
        scores["AN16"] = ("a2_block16", layer[16])
    if "AP192" in config_ids:
        ref = _as_float(reference16, (CELLS,), "block-16 first-reference maximum similarity")
        scores["AP192"] = ("ap192", layer[16] * (F32(0.5) + F32(0.5) * ref))
    if "SETS_VLM" in config_ids:
        scores["SETS_VLM"] = ("sets_vlm", _sets_scores(merger, first_merger))
    if "ADORE_SINGLE" in config_ids or "ADORE_RANK" in config_ids:
        merger_rows = _feature_tensor(unit_merger, "unit_merger", CELLS, unit=True)
        adore_merger, merger_trace = _trimmed_scores(merger_rows)
        if "ADORE_SINGLE" in config_ids:
            scores["ADORE_SINGLE"] = ("adore_merger", adore_merger)
            diagnostics["ADORE_SINGLE"] = {"merger": merger_trace}
        if "ADORE_RANK" in config_ids:
            adore_mid, mid_trace = _trimmed_scores(_adore_middle(patches16))
            scores["ADORE_RANK"] = ("adore_rank", _rank_mix(adore_merger, adore_mid, 0.5))
            diagnostics["ADORE_RANK"] = {"merger": merger_trace, "block16": mid_trace}
    return scores, diagnostics


def _mmr_controls(gram, distance, anomaly, config_ids):
    orders, diagnostics = {}, {}
    first = int(anomaly.argmax())
    minimum = anomaly.min()
    spread = anomaly.max() - minimum
    first_order = _trajectory(gram, distance, anomaly, k=BUDGET, forced_first=first)[0]
    if "MMR_A_FIRST" in config_ids:
        static = _trajectory(gram, distance, anomaly, k=BUDGET)[0]
        orders["MMR_A_FIRST"] = first_order
        diagnostics["MMR_A_FIRST"] = {
            "first_pick": first, "a0_range": float(spread), "vs_st": _difference(first_order, static),
        }
    if "MMR_A_NORM" in config_ids:
        normalized = (anomaly - minimum) / spread if spread > 0 else np.zeros_like(anomaly)
        order = _trajectory(gram, distance, normalized, k=BUDGET, forced_first=first)[0]
        orders["MMR_A_NORM"] = order
        diagnostics["MMR_A_NORM"] = {
            "first_pick": first, "a0_range": float(spread), "constant_range_fallback": int(spread == 0),
            "vs_first": _difference(order, first_order),
        }
    return orders, diagnostics


@torch.inference_mode()
def select_routes(
    *, sim, a0, merger=None, first_merger=None, unit_merger=None, nn_distances=None,
    nn_indices=None, unit_bank=None, layer_anomaly=None, reference16=None, patches16=None,
    a4=None, a5=None, config_ids=None,
):
    """Select the 54 new arms in matrix order, or only the specified arm IDs.

    ``sim`` is the raw FP32 E005 Gram matrix and ``a0`` its raw clipped anomaly map.
    Merger rows and all vectors are already in raster order. ``nn_distances`` and
    ``nn_indices`` hold the stable top 20 for each cell. Bank rows share the FP32
    normalized merger space. A2 maps are keyed by block, A4 by rank, and A5 by
    window side. ``reference16`` has one maximum similarity per cell to the first
    normal image. ``patches16`` has [576,4,H] raw or unit features.

    Each order contains 192 int64 raster IDs in pick order. Sort the IDs for
    language entry. Raw score maps are shared by key and precede rank scaling.
    ``diagnostics`` contains only JSON values. Penalty rates use each region's
    decision count and report both evaluated candidates and eventual picks.
    """
    matrix = _matrix()
    if config_ids is None:
        config_ids = tuple(matrix)
    elif isinstance(config_ids, str):
        config_ids = (config_ids,)
    else:
        config_ids = tuple(config_ids)
    if len(set(config_ids)) != len(config_ids) or set(config_ids) - set(matrix):
        raise ValueError("unknown or repeated E006 arm")
    gram, distance, anomaly = _image_scores(sim, a0)
    if len(anomaly) != CELLS:
        raise ValueError("E006 requires the locked 24x24 grid")
    rows = [matrix[arm] for arm in config_ids]
    families = {row["family"] for row in rows}
    layer_ids = {int(row["value"]) for row in rows if row["family"] == "A2"}
    if "A3" in families or "AN16" in config_ids or "AP192" in config_ids:
        layer_ids.add(16)
    layer = {
        block: _as_float(layer_anomaly[block], (CELLS,), f"block-{block} anomaly")
        for block in sorted(layer_ids)
    }
    if "A1" in families:
        nearest = _as_float(nn_distances, (CELLS, 20), "top-20 normal distances")
        if (not np.array_equal(nearest[:, 0], anomaly) or np.any(np.diff(nearest, axis=1) < 0)
                or np.any((nearest < 0) | (nearest > 2))):
            raise ValueError("top-20 distances must be sorted and begin with A0")
    else:
        nearest = None
    residuals = {}
    if "D1" in families:
        counts = {int(row["value"]) for row in rows if row["family"] == "D1"}
        residuals = _d1_distances(unit_merger, unit_bank, nn_indices, counts, nearest)
    if "D2" in families:
        percentile = _percentile(anomaly)
    if "D3" in families or "B_local" in families:
        high = np.zeros(CELLS, dtype=np.uint8)
        high[_stable_top(anomaly, BUDGET)] = 1
    if "D3" in families:
        quotas = [int(row["value"]) for row in rows if row["family"] == "D3"]
        high_order = _trajectory(
            gram, distance, anomaly, k=max(quotas), candidates=np.flatnonzero(high),
        )[0]
        low_order = _trajectory(
            gram, distance, anomaly, k=BUDGET - min(quotas), candidates=np.flatnonzero(~high.astype(bool)),
        )[0]
    if any(family.startswith("A") for family in families):
        original_sorted = np.sort(anomaly, kind="stable")

    control_scores, control_diagnostics = _known_control_maps(
        config_ids, merger=merger, first_merger=first_merger, unit_merger=unit_merger,
        layer=layer, reference16=reference16, patches16=patches16,
    )
    if "MMR_A_FIRST" in config_ids or "MMR_A_NORM" in config_ids:
        mmr_orders, mmr_diagnostics = _mmr_controls(gram, distance, anomaly, config_ids)
        control_diagnostics.update(mmr_diagnostics)
    else:
        mmr_orders = {}
    orders, anomalies, anomaly_keys, diagnostics = {}, {}, {}, {}
    for row in rows:
        arm, family = row["id"], row["family"]
        raw, key = anomaly, "a0"
        trace = control_diagnostics.get(arm, {})
        if arm in control_scores:
            key, raw = control_scores[arm]
            order = _stable_top(raw, BUDGET)
        elif arm in mmr_orders:
            order = mmr_orders[arm]
        elif arm == "KEEP_GRID":
            order = _keep_grid_order(anomaly, SIDE, BUDGET)
        elif family == "D3":
            order = _interleave(high_order, low_order, int(row["value"]), BUDGET)
        elif family.startswith("A"):
            value = float(row["value"]) if family == "A3" else int(row["value"])
            raw, key = _a_family_raw(family, value, a0=anomaly, nearest=nearest, layer=layer, a4=a4, a5=a5)
            scaled, fallback = _rank_scale(raw, original_sorted, anomaly)
            order = _trajectory(gram, distance, scaled, k=BUDGET)[0]
            trace["rank_scale_fallback"] = fallback
        elif family == "D1":
            residual, near_zero = residuals[int(row["value"])]
            order, _, fallback, _ = _trajectory(gram, distance, anomaly, k=BUDGET, residual=residual)
            trace.update(rank_scale_fallback_steps=fallback, small_residual_fallback_cells=near_zero)
        elif family == "D2":
            weight = F32(1) + F32(row["value"]) * (percentile - F32(0.5))
            order, _, fallback, _ = _trajectory(gram, distance, anomaly, k=BUDGET, diversity_weight=weight)
            trace["rank_scale_fallback_steps"] = fallback
        elif family.startswith("B_"):
            value = float(row["value"])
            beta = None
            if family == "B_fixed":
                beta = np.full(BUDGET, value, dtype=F32)
            if family == "B_progress":
                beta = _progress(row["parameter"], value, BUDGET)
            local_count = int(value) if family == "B_local" else 0
            order, _, _, stats = _trajectory(
                gram, distance, anomaly, k=BUDGET, beta=beta, high=high if local_count else None,
                local_count=local_count, penalty=True,
            )
            trace["penalty"] = _penalty_summary(stats)
        else:
            raise ValueError(f"no implemented selection for {arm}")
        orders[arm] = order
        anomalies.setdefault(key, raw)
        anomaly_keys[arm] = key
        diagnostics[arm] = trace
    return RoutesResult(orders, anomalies, anomaly_keys, diagnostics)
