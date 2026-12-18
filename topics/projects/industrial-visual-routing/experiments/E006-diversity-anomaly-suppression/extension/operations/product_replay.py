"""Replay a paired bootstrap slice with local exact reuse within each product."""

import numpy as np

from common6 import require
from stats_bootstrap6 import REPS, SEED, ProductEstimates, aggregate, product_estimates


# Axis order in conditional/resample.py.
METRICS = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_at_05')
RAW = ('micro_tp', 'fp', 'tp', 'micro_tp_at_05', 'tp_at_05', 'auroc', 'ap',
       'micro', 'normal', 'positive')


def _unique_columns(cal, test):
    owners = []
    inverse = np.empty(cal.shape[1], dtype=np.intp)
    seen = {}
    for column, (c_scores, t_scores) in enumerate(zip(cal.T, test.T, strict=True)):
        # The dictionary compares both byte strings even if their hashes collide.
        key = (c_scores.tobytes(), t_scores.tobytes())
        index = seen.setdefault(key, len(owners))
        if index == len(owners):
            owners.append(column)
        inverse[column] = index
    return owners, inverse


def evaluate(cal, test, cuts, begin, end, reps=REPS):
    """Evaluate the original slice and restore its shape and column order."""
    require(cal.arm_ids == test.arm_ids and set(cal.products) == set(test.products)
            and not (test.ids & cal.ids or test.groups & cal.groups), 'splits')
    arms = cal.arm_ids[begin:end]
    outputs = []
    observed = []
    rc, rt = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    for cat, ti in test.products.items():
        ci = cal.products[cat]
        threshold = np.asarray([cuts[cat][arm] for arm in arms])
        c_scores = cal.scores[ci, begin:end]
        t_scores = test.scores[ti, begin:end]
        owners, inverse = _unique_columns(c_scores, t_scores)
        unique_cuts = threshold[owners]
        # Let the original scorer check every cutoff if a duplicate disagrees.
        reduced = (len(owners) < len(arms) and threshold.ndim == 1
                   and threshold.dtype.kind in 'biufc'
                   and np.array_equal(threshold, unique_cuts[inverse]))
        if reduced:
            c_scores = np.take(c_scores, owners, axis=1)
            t_scores = np.take(t_scores, owners, axis=1)
            threshold = unique_cuts
        obj = product_estimates(
            c_scores, t_scores, test.labels[ti],
            [cal.samples[j]['group_id'] for j in ci],
            [test.samples[j]['group_id'] for j in ti], threshold, reps, rc, rt,
        )
        if reduced:
            # Restore the scorer's C-contiguous layout before product reductions.
            obj = ProductEstimates(
                np.take(obj.counts, inverse, axis=1), obj.totals,
                np.take(obj.auroc, inverse, axis=1), np.take(obj.ap, inverse, axis=1),
            )
        outputs.append(obj)
        observed.append(np.vstack((obj.counts[0].T, obj.auroc[0], obj.ap[0],
                                   np.repeat(obj.totals[0, :, None], len(arms), axis=1))))
    vals = aggregate(outputs)
    combined = np.stack([vals[k] for k in METRICS])
    raw = np.stack(observed)
    require(raw.shape == (len(outputs), len(RAW), end - begin)
            and combined.shape == (len(METRICS), reps + 1, end - begin)
            and np.isfinite(combined).all() and np.isfinite(raw).all(),
            'missing observed or bootstrap values')
    return combined, raw
