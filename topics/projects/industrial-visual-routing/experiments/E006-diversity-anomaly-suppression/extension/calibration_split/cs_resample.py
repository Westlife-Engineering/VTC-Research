"""Compare fixed and resampled E006 calibration and test cohorts."""

import numpy as np

from stats_bootstrap6 import (
    ArmOrder, BATCH, REPS, SEED, groups_for, mean_available, ratio, row_weights,
)


MODES = ("fixed", "calibration_only", "test_only", "both")
FIXED, CALIBRATION_ONLY, TEST_ONLY, BOTH = range(len(MODES))
METRICS = ("micro_tp", "fp", "tp", "auroc", "ap", "micro_at_05")
COUNT_METRICS = METRICS[:3]


def _product(cal, test, category, columns, frozen, rngs, counts, ranks, interpolated):
    ci, ti = cal.products[category], test.products[category]
    labels = test.labels[ti]
    masks = (labels == 1, labels == 0, labels > 0)
    cal_layout = groups_for([cal.samples[j]["group_id"] for j in ci],
                            np.zeros(len(ci), dtype=np.int8))
    test_layout = groups_for([test.samples[j]["group_id"] for j in ti], labels)

    arms = []
    for c, t, cutoff in zip(cal.scores[ci, columns].T, test.scores[ti, columns].T,
                            frozen, strict=True):
        order = ArmOrder.from_scores(c, t, labels)
        # The fixed test side needs only its descending scores by label.
        descending = -t[order.test_order]
        fixed_scores = tuple(descending[mask[order.test_order]] for mask in masks)
        # With calibration fixed, draw weights matter only at the original alarms.
        alarm = t > cutoff
        alarm_rows = tuple(np.flatnonzero(alarm & mask) for mask in masks)
        arms.append((order, fixed_scores, alarm_rows))

    n_rows = counts.shape[2]
    eligible_micro = np.empty(n_rows, dtype=np.int32)
    for begin in range(0, n_rows, BATCH):
        stop = min(begin + BATCH, n_rows)
        batch = slice(begin, stop)
        w_cal = row_weights(cal_layout, rngs[0], begin, stop)
        w_test = row_weights(test_layout, rngs[1], begin, stop)
        n_micro, n_normal, n_positive = (
            w_test[:, mask].sum(axis=1, dtype=np.int32) for mask in masks
        )
        eligible_micro[batch] = n_micro * (n_normal > 0)
        for i, (order, fixed_scores, alarm_rows) in enumerate(arms):
            threshold, alarms, auc, ap = order.estimates(w_cal, w_test, n_normal, n_positive)
            if begin == 0 and threshold[0] != frozen[i]:
                raise ValueError("observed calibration cutoff disagrees with frozen threshold")
            counts[BOTH, :, batch, i] = alarms[:, :3].T
            ranks[0, batch, i] = auc
            ranks[1, batch, i] = ap
            interpolated[batch, i] = alarms[:, 3:]
            for metric, (scores, rows) in enumerate(zip(fixed_scores, alarm_rows, strict=True)):
                counts[CALIBRATION_ONLY, metric, batch, i] = np.searchsorted(
                    scores, -threshold, side="left"
                )
                counts[TEST_ONLY, metric, batch, i] = w_test[:, rows].sum(axis=1, dtype=np.int32)

    counts[FIXED] = counts[BOTH, :, :1]
    return eligible_micro


def evaluate(cal, test, cuts, begin, end, reps=REPS):
    """Return aggregate and product draws for the requested contiguous arm slice.

    Inputs match conditional.resample.evaluate, including the per-product cuts
    mapping. The first draw is observed. Product order follows test.products.
    Aggregate axes are (mode, METRICS, draw, arm) and product axes are
    (product, mode, COUNT_METRICS, draw, arm). Product counts use int32.
    """
    if (cal.arm_ids != test.arm_ids or cal.products.keys() != test.products.keys()
            or cal.ids & test.ids or cal.groups & test.groups):
        raise ValueError("splits")
    if not 0 <= begin <= end <= len(cal.arm_ids) or reps < 0:
        raise ValueError("invalid arm slice or repetition count")

    columns = slice(begin, end)
    arms = cal.arm_ids[columns]
    n_products = len(test.products)
    shape = (reps + 1, len(arms))
    aggregate = np.empty((len(MODES), len(METRICS), *shape), dtype=np.float64)
    per_product = np.empty((n_products, len(MODES), len(COUNT_METRICS), *shape),
                           dtype=np.int32)
    ranks = np.empty((2, n_products, *shape))
    # Keep E006's product × draw × arm × interpolation layout for its reduction.
    interpolated = np.empty((n_products, *shape, 2))
    eligible_micro = np.empty((n_products, shape[0]), dtype=np.int32)
    rngs = tuple(map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2)))
    for i, category in enumerate(test.products):
        frozen = np.asarray([cuts[category][arm] for arm in arms], dtype=np.float64)
        eligible_micro[i] = _product(cal, test, category, columns, frozen, rngs,
                                     per_product[i], ranks[:, i], interpolated[i])

    np.sum(per_product, axis=0, dtype=np.float64, out=aggregate[:, :3])
    aggregate[BOTH, 5] = ratio(np.nansum(interpolated, axis=0)[..., 0],
                               eligible_micro.sum(axis=0)[:, None])
    del interpolated
    for metric, values in enumerate(ranks, start=3):
        aggregate[BOTH, metric] = mean_available(values)
    aggregate[TEST_ONLY, 3:] = aggregate[BOTH, 3:]
    aggregate[FIXED:TEST_ONLY, 3:] = aggregate[BOTH, 3:, :1]
    if not np.isfinite(aggregate).all():
        raise ValueError("missing observed or bootstrap values")
    return aggregate, per_product
