"""P51 counts and score interventions on exact product score vectors."""
from dataclasses import dataclass

import numpy as np


ARMS = ('FR', 'FO')
INTERVENTIONS = ('calibration_only', 'test_only', 'both')
COHORTS = ('micro', 'normal', 'positive')
EVENTS = ('gained_alarm', 'lost_alarm')
AP_MODES = ('FR', 'normal_only', 'anomaly_only', 'FO')
PRECISIONS = ('FP64', 'one_eighth')
JOINT = ('both_win', 'FR_only', 'FO_only', 'both_fail')
FREQ = ('score_changed', 'cal_only_gained', 'cal_only_lost', 'test_only_gained',
        'test_only_lost', 'both_gained', 'both_lost')
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
TOL = 1e-14
CHUNK = 512


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Pairs:
    unique: np.ndarray
    first: np.ndarray
    inverse: np.ndarray
    weights: np.ndarray


def distinct(rows):
    values = np.asarray(rows)
    require(values.ndim == 2 and len(values) > 0, 'nonempty exact pair keys')
    unique, first, inverse, weights = np.unique(
        values, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    require(np.array_equal(unique[inverse], values) and weights.sum() == len(values),
            'exact pair inverse')
    return Pairs(unique, first, inverse, weights)


def batches(size, block=CHUNK):
    for start in range(0, size, block):
        yield slice(start, min(start + block, size))


def cutoff(scores):
    """The observation's one-based ceil(0.95 n) ascending order statistic."""
    rank = (95 * scores.shape[-1] + 99) // 100 - 1
    order = np.argsort(scores, axis=-1, kind='stable')[..., rank, None]
    return np.take_along_axis(scores, order, axis=-1)


def alarm_events(scores, n_cal, y):
    """Compare all three interventions to FR using strict greater-than alarms."""
    require(scores.ndim == 3 and scores.shape[1:] == (2, n_cal + len(y)) and
            scores.dtype == np.float64 and np.isfinite(scores).all() and n_cal > 0 and
            np.isin(y, (0, 1, 2)).all(), 'product score and split layout')
    cal, test = scores[..., :n_cal], scores[..., n_cal:]
    cuts = cutoff(cal)
    before = test[:, 0] > cuts[:, 0]
    after = np.stack((test[:, 0] > cuts[:, 1], test[:, 1] > cuts[:, 0],
                      test[:, 1] > cuts[:, 1]), axis=1)
    gained = after & ~before[:, None, :]
    lost = before[:, None, :] & ~after
    masks = (y == 1, y == 0, y > 0)
    events = np.stack([np.stack((gained[..., m].sum(-1), lost[..., m].sum(-1)), axis=-1)
                       for m in masks], axis=2).astype(np.int32)
    observation = np.stack([np.stack((before[:, m].sum(-1), after[:, 2, m].sum(-1)), axis=1)
                            for m in masks], axis=-1).astype(np.int32)
    require(np.array_equal(events[:, 2, :, 0] - events[:, 2, :, 1],
                           observation[:, 1] - observation[:, 0]), 'strict alarm accounting')
    changed = scores[:, 0].view(np.uint64) != scores[:, 1].view(np.uint64)
    test_events = (changed[:, n_cal:], gained[:, 0], lost[:, 0], gained[:, 1], lost[:, 1],
                   gained[:, 2], lost[:, 2])
    return cuts[..., 0], observation, events, changed[:, :n_cal], test_events


class GroupFrequency:
    """Count an event once per original group even when several rows exhibit it."""

    def __init__(self, groups, eligible=None):
        unique, inverse = np.unique(groups, return_inverse=True)
        self.names = unique.tolist()
        self.order = np.argsort(inverse, kind='stable')
        self.starts = np.searchsorted(inverse[self.order], np.arange(len(unique)))
        if eligible is None:
            eligible = np.ones(len(groups), dtype=bool)
        self.eligible = np.logical_or.reduceat(np.asarray(eligible)[self.order], self.starts)
        self.values = np.zeros((2, len(FREQ), len(unique)), dtype=np.int64)

    def add(self, k, event, weights):
        groups = np.logical_or.reduceat(event[:, self.order], self.starts, axis=1)
        require(not groups[:, ~self.eligible].any(), "event outside original group cohort")
        self.values[0, k] += groups.T @ weights
        self.values[1, k] += groups.sum(axis=0)


def tie_rank(scores, y, ap):
    """AUROC with half credit for ties, or AP integrating at score-block ends."""
    require(scores.ndim == 2 and scores.shape[1] == len(y) and np.isfinite(scores).all(),
            'finite rank inputs')
    y = np.asarray(y) > 0
    total_pos = int(y.sum())
    total_neg = len(y) - total_pos
    require(total_pos and total_neg, 'both rank classes')
    order = np.argsort(-scores, axis=1, kind='stable')
    ranked = np.take_along_axis(scores, order, axis=1)
    tie_end = np.ones(ranked.shape, dtype=bool)
    tie_end[:, :-1] = ranked[:, :-1] != ranked[:, 1:]
    ends = np.flatnonzero(tie_end.ravel())
    cumulative_pos = np.cumsum(y[order].ravel(), dtype=np.int64)
    p = np.diff(cumulative_pos[ends], prepend=0)
    restart = np.r_[0, np.flatnonzero(ends % len(y) == len(y) - 1)[:-1] + 1]
    totals = cumulative_pos[ends] - np.repeat(total_pos * np.arange(len(scores)),
                                               np.diff(restart, append=len(ends)))
    # rank is the one-based index within its score row.
    rank = ends % len(y) + 1
    if ap:
        values = p * (totals / rank)
        return np.add.reduceat(values, restart) / total_pos
    n = np.diff(ends, prepend=-1) - p
    twice = p * (2 * (total_neg - (rank - totals)) + n)
    return np.add.reduceat(twice, restart) / (2 * total_pos * total_neg)


def ap_exchange(test, y):
    positive = y > 0
    rank, raw = test[:, 0], test[:, 1]
    normal = np.where(positive, rank, raw)
    anomaly = np.where(positive, raw, rank)
    variants = (rank, normal, anomaly, raw)
    return np.array([[tie_rank(s, y, ap=True) for s in score_set]
                     for score_set in (variants, tuple(np.rint(8 * x) / 8 for x in variants))]).transpose(2, 0, 1)


def joint_partition(masks, counts):
    """Compare the same draw inside one library, excluding the observed row."""
    require(masks.ndim == 3 and masks.shape[1:] == (2, 250) and
            counts.shape == masks.shape[:2] and masks.dtype == np.uint8,
            'paired bitmap geometry')
    observed = POPCOUNT[masks].sum(axis=2)
    require(np.array_equal(observed, counts), 'signed bitmap does not match the joint count')
    both = POPCOUNT[masks[:, 0] & masks[:, 1]].sum(axis=1)
    only_left, only_right = counts[:, 0] - both, counts[:, 1] - both
    neither = 2000 - both - only_left - only_right
    result = np.column_stack((both, only_left, only_right, neither)).astype(np.uint16)
    require(np.all(neither >= 0) and np.all(result.sum(axis=1) == 2000),
            'joint partition exhaustive')
    return result


def bottleneck(wins):
    require(wins.ndim == 3 and wins.shape[1:] == (2, 3), 'joint wins by arm and dataset')
    return ((wins == wins.min(axis=-1, keepdims=True)) * np.array([1, 2, 4])).sum(-1).astype(np.uint8)


def sign(x, tolerance=0):
    return np.where(x > tolerance, 1, np.where(x < -tolerance, -1, 0)).astype(np.int8)
