"""Score the same whole-group re-draw for every E006 arm.

E005-compatible order of draws: sorted category, sorted group ID within each
stratum, category-local blocks of 128 (including the observed first row).
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


BATCH = 128
REPS = 2000
SEED = 42
METRICS = (
    "auroc", "ap", "micro_recall", "fpr", "recall", "micro_at_05",
    "recall_at_05", "macro_recall", "macro_fpr", "micro_tp", "fp", "tp",
)
COUNT_METRICS = ("micro_tp", "fp", "tp", "micro_tp_at_05", "tp_at_05")


def ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0
    )


def groups_for(group_ids, labels):
    """Stratify whole groups by the set of labels present in each group."""
    group_labels = defaultdict(set)
    for group, label in zip(group_ids, labels, strict=True):
        group_labels[group].add(int(label))
    group_lookup = {group: idx for idx, group in enumerate(sorted(group_labels))}
    strata = defaultdict(list)
    for group, index in group_lookup.items():
        strata[tuple(sorted(group_labels[group]))].append(index)
    return [group_lookup[group] for group in group_ids], [strata[k] for k in sorted(strata)]


def multiplicities(layout, rng, repetitions):
    row_to_group, strata = layout
    counts = np.zeros((repetitions, sum(map(len, strata))), dtype=np.int32)
    for indices in strata:
        n = len(indices)
        counts[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    return counts[:, row_to_group]


def row_weights(layout, rng, begin, stop):
    draws = multiplicities(layout, rng, stop - begin - int(begin == 0))
    if begin == 0:
        return np.vstack((np.ones((1, len(layout[0])), dtype=np.int32), draws))
    return draws


def calibrated_values(scores_asc, order_asc, weights):
    cumulative = np.take(weights, order_asc, axis=1).cumsum(axis=1, dtype=np.int32)
    n = cumulative[:, -1]
    # Integer arithmetic implements the one-based ceil(.95 * n) order statistic.
    rank = (95 * n + 99) // 100
    return scores_asc[(cumulative >= rank[:, None]).argmax(axis=1)]


def prefix_before(cumulative, index):
    rows = np.arange(len(index))
    return np.where(index > 0, cumulative[rows, np.maximum(index - 1, 0)], 0)


@dataclass
class ArmOrder:
    cal_order: np.ndarray
    cal_sorted: np.ndarray
    test_order: np.ndarray
    starts: np.ndarray
    scores_desc: np.ndarray
    positives: np.ndarray
    micro: np.ndarray

    @classmethod
    def from_scores(cls, cal, test, label):
        cal_order = np.argsort(cal, kind="stable")
        test_order = np.argsort(-test, kind="stable")
        ordered = test[test_order]
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        sorted_label = label[test_order]
        return cls(cal_order, cal[cal_order], test_order, starts, ordered[starts],
                   sorted_label > 0, sorted_label == 1)

    def estimates(self, w_cal, w_test, n_normal, n_positive):
        thresholds = calibrated_values(self.cal_sorted, self.cal_order, w_cal)
        weights = np.take(w_test, self.test_order, axis=1)
        positive = np.add.reduceat(weights * self.positives, self.starts, axis=1, dtype=np.int32)
        normal = np.add.reduceat(weights, self.starts, axis=1, dtype=np.int32) - positive
        micro = np.add.reduceat(weights * self.micro, self.starts, axis=1, dtype=np.int32)
        p_cum, n_cum, m_cum = (x.cumsum(axis=1, dtype=np.int32) for x in (positive, normal, micro))

        # Prefix excludes exact ties at the calibrated threshold.
        strict = np.searchsorted(-self.scores_desc, -thresholds, side="left")
        counts = [prefix_before(cum, strict) for cum in (m_cum, n_cum, p_cum)]

        # E005 spends the remaining 5% false-alarm budget within one score tie block.
        # When the target is integral, use the next block with fraction zero.
        boundary = (n_cum > (n_normal // 20)[:, None]).argmax(axis=1)
        rows = np.arange(len(boundary))
        n_strict = prefix_before(n_cum, boundary)
        n_tied = normal[rows, boundary]
        alpha = ratio(.05 * n_normal - n_strict, n_tied)
        micro_five = prefix_before(m_cum, boundary) + alpha * micro[rows, boundary]
        positive_five = prefix_before(p_cum, boundary) + alpha * positive[rows, boundary]

        # Descending ROC, half credit at a tie. Pair-count arithmetic stays exact
        # through the sum. AP updates precision only at the end of each tie block.
        twice_roc = (positive * (2 * (n_normal[:, None] - n_cum) + normal)).sum(
            axis=1, dtype=np.int64
        )
        auroc = ratio(twice_roc, 2 * n_normal.astype(np.int64) * n_positive)
        precision = ratio(p_cum, p_cum + n_cum)
        ap = ratio(np.nansum(positive * precision, axis=1), n_positive)
        return thresholds, np.stack((*counts, micro_five, positive_five), axis=1), auroc, ap


@dataclass
class ProductEstimates:
    counts: np.ndarray
    totals: np.ndarray
    auroc: np.ndarray
    ap: np.ndarray

    @property
    def values(self):
        return aggregate([self])


def product_estimates(cal, test, labels, cal_groups, test_groups, cuts, repetitions,
                      cal_rng, test_rng):
    """Return the observed row followed by identically indexed draws for all arms."""
    shape = (repetitions + 1, cal.shape[1])
    counts = np.empty((*shape, len(COUNT_METRICS)))
    totals = np.empty((repetitions + 1, 3), dtype=np.int32)
    auroc, ap = np.empty(shape), np.empty(shape)
    orders = [ArmOrder.from_scores(c, t, labels) for c, t in zip(cal.T, test.T, strict=True)]
    cal_layout = groups_for(cal_groups, np.zeros(len(cal), dtype=np.int8))
    test_layout = groups_for(test_groups, labels)
    masks = (labels == 1, labels == 0, labels > 0)
    for begin in range(0, repetitions + 1, BATCH):
        stop = min(begin + BATCH, repetitions + 1)
        w_cal = row_weights(cal_layout, cal_rng, begin, stop)
        w_test = row_weights(test_layout, test_rng, begin, stop)
        den = np.stack([w_test[:, mask].sum(axis=1, dtype=np.int32) for mask in masks], axis=1)
        totals[begin:stop] = den
        for index, order in enumerate(orders):
            thresholds, alarms, area, precision = order.estimates(w_cal, w_test, den[:, 1], den[:, 2])
            if begin == 0 and thresholds[0] != cuts[index]:
                raise ValueError("observed calibration cutoff disagrees with frozen threshold")
            counts[begin:stop, index] = alarms
            auroc[begin:stop, index] = area
            ap[begin:stop, index] = precision
    return ProductEstimates(counts, totals, auroc, ap)


def mean_available(arrays):
    values = np.stack(arrays)
    return ratio(np.nansum(values, axis=0), np.isfinite(values).sum(axis=0))


def aggregate(products):
    """Pool calibrated counts and take equal-weight means of product rank metrics."""
    counts = np.sum([product.counts[:, :, :3] for product in products], axis=0)
    totals = np.sum([product.totals for product in products], axis=0)
    expected = np.nansum([product.counts[:, :, 3:] for product in products], axis=0)
    interpolated_totals = np.sum(
        [product.totals * (product.totals[:, 1:2] > 0) for product in products], axis=0
    )
    return dict(
        auroc=mean_available([product.auroc for product in products]),
        ap=mean_available([product.ap for product in products]),
        micro_recall=ratio(counts[:, :, 0], totals[:, 0, None]),
        fpr=ratio(counts[:, :, 1], totals[:, 1, None]),
        recall=ratio(counts[:, :, 2], totals[:, 2, None]),
        micro_at_05=ratio(expected[:, :, 0], interpolated_totals[:, 0, None]),
        recall_at_05=ratio(expected[:, :, 1], interpolated_totals[:, 2, None]),
        macro_recall=mean_available(
            [ratio(product.counts[:, :, 2], product.totals[:, 2, None]) for product in products]
        ),
        macro_fpr=mean_available(
            [ratio(product.counts[:, :, 1], product.totals[:, 1, None]) for product in products]
        ),
        micro_tp=counts[:, :, 0],
        fp=counts[:, :, 1],
        tp=counts[:, :, 2],
    )


def intervals(values):
    """Return percentile bounds and valid repetition counts for each column."""
    draws = values[1:]
    valid = np.isfinite(draws).sum(axis=0)
    low = np.full(values.shape[1], np.nan)
    high = np.full(values.shape[1], np.nan)
    complete = (valid == len(draws)) & (valid > 0)
    if np.any(complete):
        low[complete], high[complete] = np.quantile(draws[:, complete], (.025, .975), axis=0)
    for index in np.flatnonzero((valid > 0) & ~complete):
        sample = draws[:, index]
        low[index], high[index] = np.quantile(sample[np.isfinite(sample)], (.025, .975))
    return low, high, valid
