"""Audit β deductions from accepted test trajectories and their directed local Gram rows."""

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


SIDE = 24
CELLS = SIDE * SIDE
BUDGET = 192
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
REGIONS = ("corner", "edge", "interior")
POPULATIONS = ("candidates", "selected")
SPATIAL_FIELDS = ("count", "deduction_sum", "deducted_count", "beta_at_one_count", "anomaly_floored_count")
STAGES = ((1, 32), (33, 64), (65, 192))
STEPS = np.arange(BUDGET)
F32 = np.float32


def _grid():
    y, x = np.divmod(np.arange(CELLS), SIDE)
    dy, dx = np.asarray(OFFSETS).T
    ny, nx = y[:, None] + dy, x[:, None] + dx
    valid = (0 <= ny) & (ny < SIDE) & (0 <= nx) & (nx < SIDE)
    neighbor = np.where(valid, ny * SIDE + nx, CELLS)
    vertical = (y == 0) | (y == SIDE - 1)
    horizontal = (x == 0) | (x == SIDE - 1)
    region = 2 - vertical.astype(int) - horizontal.astype(int)
    return neighbor, valid, region


NEIGHBOR, VALID, REGION = _grid()
REGION_IDS = tuple(np.flatnonzero(REGION == i) for i in range(len(REGIONS)))


@dataclass(frozen=True)
class Arm:
    id: str
    family: str
    parameter: str
    value: float
    schedule: np.ndarray | None


def _schedule(parameter, value):
    if parameter == "beta":
        return np.full(BUDGET, value, dtype=F32)
    progress = STEPS.astype(np.float64) / (BUDGET - 1)
    if parameter == "linear_max":
        return (value * progress).astype(F32)
    if parameter == "power_mean025":
        powered = progress ** value
        return (0.25 * powered / powered.mean()).astype(F32)
    if parameter == "count_scale":
        return None
    raise ValueError(f"unknown beta parameter {parameter!r}")


@lru_cache(maxsize=1)
def _arms():
    with Path(__file__).with_name("matrix.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["family"].startswith("B_")]
    if len(rows) != 14 or len({row["id"] for row in rows}) != 14:
        raise ValueError("expected 14 new beta arms")
    methods = [("ST", "B_fixed", "beta", 0.0), ("DY", "B_fixed", "beta", 1.0)]
    methods.extend((row["id"], row["family"], row["parameter"], float(row["value"])) for row in rows)
    return tuple(Arm(*method, _schedule(*method[2:])) for method in methods)


def _selection(record):
    order = np.asarray(record["selection_order"])
    if (order.dtype.kind not in "iu" or order.shape != (BUDGET,)
            or order.min() < 0 or order.max() >= CELLS or len(np.unique(order)) != BUDGET):
        raise ValueError("selection order must contain 192 distinct raster indices")
    if "selected" in record and not np.array_equal(np.sort(order), record["selected"]):
        raise ValueError("selection order and language-model entry indices disagree")
    return order.astype(np.int64, copy=False)


def _spatial_stats(eligible, deduction, capped, floored):
    return (
        np.count_nonzero(eligible),
        np.sum(deduction, where=eligible, dtype=np.float64),
        np.count_nonzero(eligible & (deduction > 0)),
        np.count_nonzero(eligible & capped),
        np.count_nonzero(eligible & floored),
    )


def _measure(arm, order, anomaly, contribution, high):
    # An outgoing edge of the pick at t first contributes to its target at t+1.
    selected_sources = order[:-1]
    destinations = NEIGHBOR[selected_sources]
    loc, direction = np.nonzero(destinations != CELLS)
    targets = destinations[loc, direction]
    time = loc + 1
    cover = np.zeros((CELLS, BUDGET), dtype=F32)
    cover[targets, time] = contribution[selected_sources[loc], direction]
    np.maximum.accumulate(cover, axis=1, out=cover)

    if arm.schedule is None:
        counts = np.zeros(cover.shape, dtype=np.int8)
        contributes_to_count = high[selected_sources[loc]]
        counts[targets[contributes_to_count], time[contributes_to_count]] = 1
        np.cumsum(counts, axis=1, dtype=np.int8, out=counts)
        beta = np.minimum(F32(1), counts.astype(F32) / F32(arm.value))
    else:
        beta = np.broadcast_to(arm.schedule, cover.shape)

    penalty = beta * cover
    deduction = F32(4) * np.minimum(anomaly[:, None], penalty)
    capped = beta == F32(1)
    floored = (anomaly[:, None] > 0) & (penalty >= anomaly[:, None])
    chosen = (order, STEPS)
    selected = deduction[chosen]
    picks = np.stack((beta[chosen], cover[chosen], selected, selected > 0, capped[chosen], floored[chosen]))

    selection_step = np.full(CELLS, BUDGET, dtype=np.int64)
    selection_step[order] = STEPS
    eligible = STEPS[None, :] <= selection_step[:, None]
    spatial = np.empty((len(POPULATIONS), len(REGIONS), len(SPATIAL_FIELDS)), dtype=np.float64)
    for index, ids in enumerate(REGION_IDS):
        spatial[0, index] = _spatial_stats(eligible[ids], deduction[ids], capped[ids], floored[ids])
        spatial[1, index] = _spatial_stats(REGION[order] == index, selected, capped[chosen], floored[chosen])
    return picks, spatial, selection_step


def _verify_spatial(expected, recorded, label):
    # Each deduction is an FP32 value. The audit and selector reduce in different
    # orders in FP64, so compare only aggregate sums with a rounding tolerance.
    rate_indices = {"deducted_rate": 2, "beta_at_one_rate": 3, "anomaly_floored_rate": 4}
    for population_index, population in enumerate(POPULATIONS):
        for region_index, region in enumerate(REGIONS):
            location = f"{label}/{population}/{region}"
            got = recorded.get(population, {}).get(region)
            if not isinstance(got, dict):
                raise ValueError(f"{location}: missing recorded beta statistics")
            values = expected[population_index, region_index]
            for key, wanted in zip(SPATIAL_FIELDS, values):
                actual = got.get(key)
                if key == "deduction_sum":
                    matches = type(actual) in (int, float) and math.isclose(
                        actual, wanted, rel_tol=1e-12, abs_tol=1e-12,
                    )
                else:
                    matches = type(actual) is int and actual == wanted
                if not matches:
                    raise ValueError(f"{location}: {key} expected {wanted}, recorded {actual}")
            for key, position in rate_indices.items():
                rate = float(values[position] / values[0]) if values[0] else None
                actual = got.get(key)
                if actual != rate:
                    raise ValueError(f"{location}: {key} expected {rate}, recorded {actual}")


@dataclass
class Totals:
    images: int
    timing: np.ndarray
    spatial: np.ndarray
    versus: np.ndarray

    @classmethod
    def empty(cls, size):
        return cls(
            0,
            np.zeros((size, 6, BUDGET), dtype=np.float64),
            np.zeros((size, len(POPULATIONS), len(REGIONS), len(SPATIAL_FIELDS)), dtype=np.float64),
            np.zeros((size, 9), dtype=np.float64),
        )


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _spatial_row(values):
    count, deduction, adjusted, saturated, floored = values
    return dict(
        decision_count=int(count), deduction_sum=float(deduction), mean_deduction=_ratio(deduction, count),
        deducted_count=int(adjusted), deducted_rate=_ratio(adjusted, count),
        beta_at_one_count=int(saturated), beta_at_one_rate=_ratio(saturated, count),
        anomaly_floored_count=int(floored), anomaly_floored_rate=_ratio(floored, count),
    )


def _relative(steps, orders, dy_step, dy_index):
    deductions = steps[:, 2].sum(axis=1, dtype=np.float64)
    delta = deductions - deductions[dy_index]
    order_changed = orders != orders[dy_index]
    changed = np.any(order_changed, axis=1)
    first_difference = np.where(changed, order_changed.argmax(axis=1) + 1, 0)
    common = np.maximum(dy_step[orders], STEPS[None, :])
    return np.stack((
        delta, delta < 0, delta == 0, delta > 0, changed, first_difference,
        (common < 32).sum(axis=1), (common < 64).sum(axis=1), (common < 192).sum(axis=1),
    ), axis=1)


class PenaltyStudy:
    """Collect test images and return pooled rows after independent FP32 replay.

    ``sim[j, d]`` is the raw cosine dot product from source cell j to the
    destination at ``OFFSETS[d]``. Invalid boundary entries are zero. Each
    example must come from the same dataset and split as its historical row.

    Spatial means use all decisions in the named population and region.
    ``beta_at_one`` means full nominal strength. ``anomaly_floored`` means that
    a positive anomaly term reached zero after subtraction. Timing traces use
    one actual winner per image and pick. Comparisons against DY pair the same
    images but each arm follows its own selected prefix.
    """

    def __init__(self, dataset):
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset must be a non-empty string")
        self.dataset = dataset
        self.arms = _arms()
        self.ids = set()
        self.groups = {name: Totals.empty(len(self.arms)) for name in ("all", "micro", "normal")}

    def add(self, s, prior, row, *, sim):
        sample_id = s["id"]
        key = (self.dataset, "test", sample_id)
        for record in (s, prior, row):
            if tuple(record.get(k) for k in ("source", "split", "id")) != key:
                raise ValueError(f"{sample_id}: unmatched beta test record")
        if sample_id in self.ids:
            raise ValueError(f"{sample_id}: duplicate beta test record")
        if (not isinstance(sim, np.ndarray) or sim.dtype != F32 or sim.shape != NEIGHBOR.shape
                or not sim.flags.c_contiguous or not np.isfinite(sim).all() or np.any(sim[~VALID] != 0)):
            raise ValueError(f"{sample_id}: invalid directed eight-neighbor Gram")
        anomaly = np.asarray(prior["a0"], dtype=F32)
        if anomaly.shape != (CELLS,) or not np.isfinite(anomaly).all() or ((anomaly < 0) | (anomaly > 2)).any():
            raise ValueError(f"{sample_id}: invalid historical A0")
        # C_i attends to all selected neighbors. Only the local β count uses the high pool.
        contribution = np.maximum(F32(0), sim) * anomaly[:, None]
        high = np.zeros(CELLS, dtype=bool)
        high[np.argsort(-anomaly, kind="stable")[:BUDGET]] = True

        ordered, steps, spatial = [], [], []
        for arm in self.arms:
            historical = arm.id in ("ST", "DY")
            record = (prior["arms"] if historical else row["outputs"])[arm.id]
            order = _selection(record)
            trace, values, selection_step = _measure(arm, order, anomaly, contribution, high)
            if arm.id == "DY":
                dy_index, dy_step = len(ordered), selection_step
            if not historical:
                summary = row["route_diagnostics"].get(arm.id, {}).get("penalty", {})
                _verify_spatial(values, summary, f"{self.dataset}/{sample_id}/{arm.id}")
            ordered.append(order)
            steps.append(trace)
            spatial.append(values)

        steps = np.stack(steps)
        spatial = np.stack(spatial)
        relative = _relative(steps, np.stack(ordered), dy_step, dy_index)
        names = ["all"]
        if s.get("micro"):
            names.append("micro")
        if s.get("gold") == 0:
            names.append("normal")
        # Commit only after every arm and saved diagnostic has passed.
        for name in names:
            totals = self.groups[name]
            totals.images += 1
            totals.timing += steps
            totals.spatial += spatial
            totals.versus += relative
        self.ids.add(sample_id)

    def tables(self):
        tables = {name: [] for name in ("beta_spatial", "beta_timing", "beta_stages", "beta_vs_dy")}
        for group, totals in self.groups.items():
            n = totals.images
            if not n:
                continue
            dy = totals.timing[1, 2]
            for index, arm in enumerate(self.arms):
                key = dict(dataset=self.dataset, subset=group, arm=arm.id, family=arm.family,
                           parameter=arm.parameter, value=arm.value, images=n)
                for population, regions in zip(POPULATIONS, totals.spatial[index]):
                    for region, values in zip(("all", *REGIONS), (regions.sum(axis=0), *regions)):
                        tables["beta_spatial"].append(dict(
                            **key, population=population, region=region, **_spatial_row(values),
                        ))

                beta, cover, deduction, adjusted, saturated, floored = totals.timing[index]
                cumulative = np.cumsum(deduction)
                delta_cumulative = np.cumsum(deduction - dy)
                for t in STEPS:
                    tables["beta_timing"].append(dict(
                        **key, pick=int(t + 1), mean_beta=float(beta[t] / n), mean_cover=float(cover[t] / n),
                        mean_deduction=float(deduction[t] / n), deducted_rate=float(adjusted[t] / n),
                        beta_at_one_rate=float(saturated[t] / n), anomaly_floored_rate=float(floored[t] / n),
                        mean_cumulative_deduction=float(cumulative[t] / n),
                        mean_cumulative_deduction_delta_vs_dy=float(delta_cumulative[t] / n),
                    ))
                for first, last in STAGES:
                    phase = slice(first - 1, last)
                    exposures = n * (last - first + 1)
                    tables["beta_stages"].append(dict(
                        **key, first_pick=first, last_pick=last, decision_count=exposures,
                        mean_beta=float(beta[phase].sum() / exposures),
                        mean_cover=float(cover[phase].sum() / exposures),
                        mean_deduction=float(deduction[phase].sum() / exposures),
                        mean_stage_deduction=float(deduction[phase].sum() / n),
                        mean_cumulative_deduction=float(cumulative[last - 1] / n),
                        mean_stage_deduction_delta_vs_dy=float((deduction[phase] - dy[phase]).sum() / n),
                        deducted_rate=float(adjusted[phase].sum() / exposures),
                        beta_at_one_rate=float(saturated[phase].sum() / exposures),
                        anomaly_floored_rate=float(floored[phase].sum() / exposures),
                    ))
                delta, less, same, more, changed, first, k32, k64, k192 = totals.versus[index]
                tables["beta_vs_dy"].append(dict(
                    **key, mean_total_deduction_delta_vs_dy=float(delta / n), lower_deduction_images=int(less),
                    same_deduction_images=int(same), higher_deduction_images=int(more),
                    same_order_images=n - int(changed), mean_first_divergence_pick=_ratio(first, changed),
                    mean_overlap_at_32=float(k32 / n), mean_overlap_at_64=float(k64 / n),
                    mean_overlap_at_192=float(k192 / n),
                ))
        return tables
