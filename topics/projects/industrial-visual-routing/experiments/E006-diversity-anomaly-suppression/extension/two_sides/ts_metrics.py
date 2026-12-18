"""Tied AP, pair-rank AUROC and paired assignment summaries for P21d."""
import numpy as np

from high_metrics import METRICS, MODES, OUTCOMES, AP_TOL as TOL, require, strata, transition

SIDES = ('high', 'low')
ENDPOINTS = ('L', 'U')
FULL = ('L', 'U', 'W', 'AP192')
COMPARISONS = ('U-L', 'W-L', 'W-U')
REGIONS = ('high_high', 'low_low', 'pos_high_neg_low', 'pos_low_neg_high')
STAGES = ('high_point', 'low_point', 'high_omissions', 'low_omissions',
          'w_over_l', 'w_over_u', 'pass')
DRAW_BLOCK = 256


def grouped_metrics(total, pos):
    """Evaluate one or more descending tie-block count sequences."""
    total = np.asarray(total)
    pos = np.asarray(pos)
    seen = total.cumsum(axis=-1, dtype=np.int64)
    seen_pos = pos.cumsum(axis=-1, dtype=np.int64)
    neg = total - pos
    n_pos = seen_pos[..., -1]
    n_neg = seen[..., -1] - n_pos
    require(np.all((n_pos > 0) & (n_neg > 0)), 'each side must have both label classes')

    precision = np.divide(seen_pos, seen, out=np.zeros_like(seen, dtype=float), where=seen > 0)
    ap = (pos * precision).sum(axis=-1) / n_pos
    lower_neg = n_neg[..., None] - seen + seen_pos
    twice = (pos * (2 * lower_neg + neg)).sum(axis=-1)
    auc = twice / (2 * n_pos * n_neg)
    return np.stack((ap, auc), axis=-1)


def score_metrics(y, score):
    order, _, starts, sizes = strata(y, score)
    return grouped_metrics(sizes, np.add.reduceat(y[order], starts))


def assignment_metrics(y, score, high):
    """Return [assignment, side, metric] with both sides sharing each tie order."""
    require(high.ndim == 2 and high.shape[1] == len(y) and high.dtype == np.bool_,
            'assignment mask shape or dtype')
    order, _, starts, sizes = strata(y, score)
    labels = y[order].astype(bool)
    positions = np.add.reduceat(labels, starts, dtype=np.int32)
    out = np.empty((len(high), len(SIDES), len(METRICS)))
    for start in range(0, len(high), DRAW_BLOCK):
        stop = min(start + DRAW_BLOCK, len(high))
        mask = high[start:stop].take(order, axis=1)
        count = np.add.reduceat(mask, starts, axis=1, dtype=np.int32)
        pos = np.add.reduceat(mask & labels, starts, axis=1, dtype=np.int32)
        out[start:stop, 0] = grouped_metrics(count, pos)
        out[start:stop, 1] = grouped_metrics(sizes - count, positions - pos)
    return out


def preference(left, right):
    """Return U-L for high and L-U for low on the same assignment."""
    require(left.shape == right.shape and left.shape[-3:] == (2, 2, 2), 'endpoint shape')
    result = right - left
    result[..., 1, :, :] *= -1
    return result


def summarize(difference):
    """Count 4,095 random assignments against the separate observed assignment."""
    require(difference.ndim == 5 and difference.shape[1] > 1, 'assignment contrast shape')
    observed = difference[:, 0]
    random = difference[:, 1:]
    relative = random - observed[:, None]
    positive = random > TOL
    return dict(random_observed=observed,
                random_mean=random.mean(axis=1),
                random_exceed=(relative > TOL).sum(axis=1, dtype=np.int32),
                random_tied=(np.abs(relative) <= TOL).sum(axis=1, dtype=np.int32),
                random_positive=positive.sum(axis=1, dtype=np.int32),
                random_negative=(random < -TOL).sum(axis=1, dtype=np.int32),
                random_both=positive.all(axis=2).sum(axis=1, dtype=np.int32),
                random_both_tail=(relative >= -TOL).all(axis=2).sum(axis=1, dtype=np.int32),
                random_all=positive.all(axis=(2, 3, 4)).sum(axis=1, dtype=np.int32))


def omission_summary(removed, queries, labels):
    """Summarize [mode, image, metric] oriented differences in original image order."""
    extremes = np.stack((removed.min(axis=1), removed.max(axis=1)), axis=-1)
    positions = np.stack((removed.argmin(axis=1), removed.argmax(axis=1)), axis=-1)
    values = [removed[:, labels == label] for label in (0, 1)]
    counts = np.stack([np.stack(((x < -TOL).sum(axis=1),
                                 (np.abs(x) <= TOL).sum(axis=1),
                                 (x > TOL).sum(axis=1)), axis=-1) for x in values], axis=-2)
    return extremes, queries[positions], counts


def stage_flags(point, extrema, full):
    criteria = [*np.all(point > TOL, axis=(1, 2)),
                *np.all(extrema[..., 0] > TOL, axis=(1, 2)),
                *np.all(full[:, 2:3, 0] - full[:, :2, 0] > TOL, axis=0)]
    return np.array([*criteria, all(criteria)], dtype=bool)


def pair_regions(y, high):
    pos, neg = high[y == 1], high[y == 0]
    return tuple(np.ix_(np.flatnonzero(p), np.flatnonzero(n))
                 for p, n in ((pos, neg), (~pos, ~neg), (pos, ~neg), (~pos, neg)))


def signs(y, score):
    return np.sign(score[y == 1, None] - score[None, y == 0]).astype(np.int8)


def pair_contributions(y, score, fixed, regions):
    """Partition each endpoint transition by the positive and negative gate memberships."""
    out = np.empty((len(COMPARISONS), len(REGIONS), len(OUTCOMES), len(OUTCOMES)), dtype=np.int32)
    pos, neg = score[y == 1], score[y == 0]
    for j, (rp, rn) in enumerate(regions):
        left, right = (x[rp, rn] for x in fixed)
        if j < 2:
            joint = (right, left)[j]
        else:
            pos_col, neg_col = (1, 0) if j == 2 else (0, 1)
            joint = np.sign(pos[rp, pos_col] - neg[rn, neg_col]).astype(np.int8)
        for k, (before, after) in enumerate(((left, right), (left, joint), (right, joint))):
            out[k, j] = transition(before, after)
    return out
