"""Paired design contrasts with the physical object as the resampling unit."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

DRAWS = 2_000
SEED = 42


@dataclass(frozen=True)
class Stratum:
    category: str
    indices: np.ndarray
    object_weights: np.ndarray
    object_count: int


@dataclass(frozen=True)
class Scope:
    name: str
    strata: tuple[Stratum, ...]
    categories: tuple[str, ...]


def draw_scope(name, categories, objects, include, *, draws=DRAWS, seed=SEED):
    """Reuse object multiplicities in every comparison on the same slice."""
    rng = np.random.default_rng(seed)
    included = np.flatnonzero(include)
    levels = tuple(sorted(set(categories)))
    strata = []
    for category in levels:
        indices = np.array([i for i in included if categories[i] == category], dtype=np.intp)
        if not len(indices):
            continue
        _, labels = np.unique([objects[i] for i in indices], return_inverse=True)
        n = int(labels.max()) + 1
        sampled = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        strata.append(Stratum(category, indices, sampled[:, labels], n))
    return Scope(name, tuple(strata), levels)


def _means(values, strata):
    estimates = []
    replicates = []
    for stratum in strata:
        values_in_class = values[stratum.indices]
        weights = stratum.object_weights
        estimates.append(values_in_class.mean(axis=0))
        replicates.append(weights @ values_in_class / weights.sum(axis=1, keepdims=True))
    return estimates, replicates


def _estimate(metric, estimate, samples):
    if estimate is None:
        return {f"{metric}_{field}": None for field in ("delta", "ci_low", "ci_high")}
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return {f"{metric}_delta": float(estimate), f"{metric}_ci_low": float(lo), f"{metric}_ci_high": float(hi)}


def _denominator(strata):
    return {
        "visible_n": sum(len(stratum.indices) for stratum in strata),
        "object_n": sum(stratum.object_count for stratum in strata),
        "effective_categories": len(strata),
    }


def _add_counts(row, left, right, indices):
    a, b = left[indices], right[indices]
    row.update(
        hit_gain_n=int(((a > 0) & (b == 0)).sum()), hit_loss_n=int(((a == 0) & (b > 0)).sum()),
        both_hit_n=int(((a > 0) & (b > 0)).sum()), both_miss_n=int(((a == 0) & (b == 0)).sum()),
        recall_gain_n=int((a > b).sum()), recall_loss_n=int((a < b).sum()),
        recall_tie_n=int((a == b).sum()),
    )


def paired_rows(scope, left, right, total):
    """Return macro and per-category deltas and both directions of observed transitions."""
    recall_delta = np.divide(left - right, total, out=np.zeros(len(total)), where=total > 0)
    hit_delta = (left > 0).astype(np.int8) - (right > 0)
    values = np.column_stack((hit_delta, recall_delta))
    estimates, replicates = _means(values, scope.strata)
    per_class = {s.category: (s, means, samples) for s, means, samples in zip(
        scope.strata, estimates, replicates, strict=True
    )}
    selected = np.concatenate([s.indices for s in scope.strata]) if scope.strata else np.array([], dtype=np.intp)
    full = {"category": None, **_denominator(scope.strata)}
    _add_counts(full, left, right, selected)
    mean = np.mean(estimates, axis=0) if estimates else (None, None)
    draws = np.mean(replicates, axis=0).T if replicates else (None, None)
    full.update(_estimate("hit", mean[0], draws[0]), **_estimate("recall", mean[1], draws[1]))
    rows = [full]
    for category in scope.categories:
        stratum, mean, draws = per_class.get(category, (None, (None, None), (None, None)))
        indices = stratum.indices if stratum else np.array([], dtype=np.intp)
        per = {"category": category, **_denominator((stratum,) if stratum else ())}
        _add_counts(per, left, right, indices)
        if stratum:
            draws = draws.T
        per.update(_estimate("hit", mean[0], draws[0]), **_estimate("recall", mean[1], draws[1]))
        rows.append(per)
    return rows


def retention_rows(scope, counts, total):
    """Describe the observed eligible views with exact class-level denominators."""
    by_category = {}
    for stratum in scope.strata:
        idx = stratum.indices
        hit = int((counts[idx] > 0).sum())
        recall = math.fsum(counts[i] / total[i] for i in idx) / len(idx)
        by_category[stratum.category] = {
            **_denominator((stratum,)), "hit_n": hit, "positive_cells": int(total[idx].sum()),
            "retained_defect_cells": int(counts[idx].sum()), "hit_rate": hit / len(idx),
            "defect_cell_recall": recall,
        }
    rows = list(by_category.values())
    result = [{
        "category": None, **_denominator(scope.strata),
        **{field: sum(row[field] for row in rows) for field in ("hit_n", "positive_cells", "retained_defect_cells")},
        **{field: math.fsum(row[field] for row in rows) / len(rows) if rows else None
           for field in ("hit_rate", "defect_cell_recall")},
    }]
    for category in scope.categories:
        row = by_category.get(category, {
            **_denominator(()), "hit_n": 0, "positive_cells": 0, "retained_defect_cells": 0,
            "hit_rate": None, "defect_cell_recall": None,
        })
        result.append({"category": category, **row})
    return result
