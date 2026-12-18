"""Tie-aware AP and exact single-image deletion for the P20d score swaps."""
from dataclasses import dataclass

import numpy as np

STATES = ("base", "normal", "anomaly", "lower")
STRATA = ("low", "high", "all")
EPS = 1e-12


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Ranking:
    """Image-indexed counts and contributions, with deletion results by stratum."""

    at_or_above_pos: np.ndarray
    at_or_above_neg: np.ndarray
    tied_pos: np.ndarray
    tied_neg: np.ndarray
    credit: np.ndarray
    ap: np.ndarray
    deleted_ap: np.ndarray


def rank(y, high, score):
    _, block, size = np.unique(-score, return_inverse=True, return_counts=True)
    positives = np.bincount(block[y], minlength=len(size))
    high_positives = np.bincount(block[y & high], minlength=len(size))
    stratum_pos = np.column_stack((positives - high_positives, high_positives, positives))
    seen = size.cumsum()
    seen_pos = positives.cumsum()
    precision = seen_pos / seen
    pos_n = int(y.sum())
    numerator = (stratum_pos * precision[:, None]).sum(axis=0)

    # Deleting one member affects its entire tie block and every block below.
    # The block's remaining positives use the new precision. A singleton
    # first block disappears, represented here by zero updated precision.
    deleted_ap = np.empty((len(y), len(STRATA)))
    for label in (False, True):
        mask = y == label
        new_precision = np.divide(seen_pos - int(label), seen - 1,
                                  out=np.zeros_like(precision), where=seen > 1)
        effects = stratum_pos * (new_precision - precision)[:, None]
        suffix = effects[::-1].cumsum(axis=0)[::-1]
        at = block[mask]
        remaining = numerator + suffix[at]
        if label:
            remaining[np.arange(len(at)), high[mask].astype(int)] -= new_precision[at]
            remaining[:, 2] -= new_precision[at]
        remaining_positives = pos_n - int(label)
        if remaining_positives:
            deleted_ap[mask] = remaining / remaining_positives
        else:
            deleted_ap[mask] = np.nan
    return Ranking(seen_pos[block], (seen - seen_pos)[block], positives[block],
                   (size - positives)[block], precision[block] * y / pos_n,
                   numerator / pos_n, deleted_ap)


def effects(values):
    """Return all-minus-base and the mean marginal contribution of either side."""
    base, normal, anomaly, lower = values
    return lower - base, ((normal - base) + (lower - anomaly)) / 2, (
        (anomaly - base) + (lower - normal)) / 2


def analyze(y, high, base, lower):
    ensure(y.dtype == high.dtype == bool and y.ndim == 1
           and y.shape == high.shape == base.shape == lower.shape
           and np.isfinite(base).all() and np.isfinite(lower).all() and y.any()
           and np.array_equal(base[high], lower[high]), "invalid AP subsets or score swap")
    normal = np.where(~high & ~y, lower, base)
    anomaly = np.where(~high & y, lower, base)
    rankings = [rank(y, high, x) for x in (base, normal, anomaly, lower)]
    scores = np.array([r.ap for r in rankings])
    delta, normal_shapley, anomaly_shapley = effects(scores)
    np.testing.assert_allclose(delta, normal_shapley + anomaly_shapley, rtol=0, atol=EPS)
    np.testing.assert_allclose(scores[:, :2].sum(1), scores[:, 2], rtol=0, atol=EPS)
    for r in rankings:
        np.testing.assert_allclose(r.credit[high].sum(), r.ap[1], rtol=0, atol=EPS)
        np.testing.assert_allclose(r.credit[~high].sum(), r.ap[0], rtol=0, atol=EPS)
    high_deleted = np.array([r.deleted_ap[:, 1] for r in rankings])
    deleted_delta, deleted_normal, deleted_anomaly = effects(high_deleted)
    np.testing.assert_allclose(deleted_delta, deleted_normal + deleted_anomaly, rtol=0, atol=EPS)
    return rankings, np.column_stack((deleted_delta, deleted_normal))


def direction(value):
    return np.sign(np.where(np.abs(value) <= EPS, 0., value))


def deletion_stats(full, values):
    valid = values[np.isfinite(values)]
    result = dict(deletions=len(values), defined=len(valid))
    if not len(valid):
        return dict(**result, after_min="", after_max="", shift_min="", shift_max="",
                    sign_reversals=0, to_zero=0, from_zero=0)
    previous = direction(full)
    after = direction(valid)
    return dict(**result, after_min=valid.min(), after_max=valid.max(),
                shift_min=(valid - full).min(), shift_max=(valid - full).max(),
                sign_reversals=int(np.count_nonzero(previous * after < 0)),
                to_zero=int(np.count_nonzero((previous != 0) & (after == 0))),
                from_zero=int(np.count_nonzero((previous == 0) & (after != 0))))
