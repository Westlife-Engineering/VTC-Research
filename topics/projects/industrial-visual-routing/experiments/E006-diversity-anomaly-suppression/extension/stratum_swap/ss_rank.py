"""Average precision, AUROC and gate-pair contributions for score assignments."""

from typing import NamedTuple

import numpy as np


_DRAW_BLOCK = 256


class _Ranks(NamedTuple):
    positive: np.ndarray
    negative: np.ndarray
    positive_last: np.ndarray
    negative_before: np.ndarray
    negative_through: np.ndarray


def _ranks(score, positive, negative):
    """Prepare descending orders and the boundaries of every positive's tie."""
    pos_order = np.argsort(score[positive])
    neg_order = np.argsort(score[negative])
    ascending_pos = score[positive[pos_order]]
    ascending_neg = score[negative[neg_order]]
    descending_pos = ascending_pos[::-1]
    return _Ranks(
        positive[pos_order[::-1]],
        negative[neg_order[::-1]],
        len(positive) - 1 - np.searchsorted(ascending_pos, descending_pos, side="left"),
        len(negative) - np.searchsorted(ascending_neg, descending_pos, side="right"),
        len(negative) - np.searchsorted(ascending_neg, descending_pos, side="left"),
    )


def _counts(ranks, pos_mask, neg_mask):
    """Count selected positives through each tie and negatives at both boundaries."""
    pos_prefix = np.cumsum(pos_mask, axis=1, dtype=np.int32)
    neg_prefix = np.empty((len(neg_mask), neg_mask.shape[1] + 1), dtype=np.int32)
    neg_prefix[:, 0] = 0
    np.cumsum(neg_mask, axis=1, dtype=np.int32, out=neg_prefix[:, 1:])
    return (
        pos_prefix.take(ranks.positive_last, axis=1),
        neg_prefix.take(ranks.negative_before, axis=1),
        neg_prefix.take(ranks.negative_through, axis=1),
        pos_prefix[:, -1],
        neg_prefix[:, -1],
    )


def _ap(pos_mask, pos_seen, neg_seen, n_pos):
    # Every selected positive in a tie has the precision at the end of that tie.
    precision = pos_seen / np.maximum(pos_seen + neg_seen, 1)
    return np.einsum("ij,ij->i", precision, pos_mask) / n_pos


def _pair_sum(pos_mask, twice_wins):
    return np.einsum("ij,ij->i", twice_wins, pos_mask, dtype=np.int64)


def _write_pairs(out, hh, ll, positive_high, total):
    out[:, 0] = hh
    out[:, 1] = ll
    out[:, 2] = positive_high - hh
    out[:, 3] = total - positive_high - ll


def _endpoint(ranks, assignment, metrics, pair, n_pos, n_neg, denominator):
    pos_seen = (ranks.positive_last + 1).astype(np.int32)
    neg_seen = ranks.negative_through.astype(np.int32)
    # Count two points per strict win and one per tie.
    twice_wins = (2 * n_neg - ranks.negative_before - ranks.negative_through).astype(np.int32)
    total = twice_wins.sum(dtype=np.int64)
    metrics[:, 2, 0] = (pos_seen / (pos_seen + neg_seen)).mean()
    metrics[:, 2, 1] = total / denominator

    for start in range(0, len(assignment), _DRAW_BLOCK):
        stop = start + _DRAW_BLOCK
        block = assignment[start:stop]
        pos_mask = block.take(ranks.positive, axis=1)
        neg_mask = block.take(ranks.negative, axis=1)
        high_pos, high_neg_before, high_neg, high_n_pos, high_n_neg = _counts(
            ranks, pos_mask, neg_mask
        )
        low_n_pos = n_pos - high_n_pos
        low_n_neg = n_neg - high_n_neg
        if not np.all((high_n_pos > 0) & (high_n_neg > 0) & (low_n_pos > 0) & (low_n_neg > 0)):
            raise ValueError("each assignment side must have both label classes")

        low_mask = ~pos_mask
        high_twice = 2 * high_n_neg[:, None] - high_neg_before - high_neg
        low_twice = twice_wins - high_twice
        hh = _pair_sum(pos_mask, high_twice)
        ll = _pair_sum(low_mask, low_twice)
        side_metrics = metrics[start:stop]
        side_metrics[:, 0, 0] = _ap(pos_mask, high_pos, high_neg, high_n_pos)
        side_metrics[:, 1, 0] = _ap(low_mask, pos_seen - high_pos, neg_seen - high_neg, low_n_pos)
        side_metrics[:, 0, 1] = hh / (2 * high_n_pos.astype(np.int64) * high_n_neg)
        side_metrics[:, 1, 1] = ll / (2 * low_n_pos.astype(np.int64) * low_n_neg)
        positive_high = np.einsum("ij,j->i", pos_mask, twice_wins, dtype=np.int64)
        _write_pairs(pair[start:stop], hh, ll, positive_high, total)


def _switched(ranks, assignment, metrics, pairs, n_pos, n_neg, denominator):
    # The mixed order contains both scores for each sample. One entry is active per sample.
    width = assignment.shape[1]
    pos_upper = ranks.positive >= width
    neg_upper = ranks.negative >= width
    pos_column = ranks.positive % width
    neg_column = ranks.negative % width

    metrics[:, 2, 0] = metrics[:, 1, 0]
    metrics[:, 2, 1] = metrics[:, 0, 1]
    for start in range(0, len(assignment), _DRAW_BLOCK):
        stop = start + _DRAW_BLOCK
        block = assignment[start:stop]
        pos_mask = block.take(pos_column, axis=1)
        neg_mask = block.take(neg_column, axis=1)
        np.equal(pos_mask, pos_upper, out=pos_mask)
        np.equal(neg_mask, neg_upper, out=neg_mask)
        pos_seen, neg_before, neg_seen, _, _ = _counts(ranks, pos_mask, neg_mask)
        twice_wins = 2 * n_neg - neg_before - neg_seen
        total = _pair_sum(pos_mask, twice_wins)
        positive_high = _pair_sum(pos_mask & pos_upper, twice_wins)

        metrics[start:stop, 2, 2, 0] = _ap(pos_mask, pos_seen, neg_seen, n_pos)
        metrics[start:stop, 2, 2, 1] = total / denominator
        _write_pairs(pairs[start:stop, 2], pairs[start:stop, 1, 0],
                     pairs[start:stop, 0, 1], positive_high, total)


def evaluate(y, low, high, assignment):
    """Evaluate L=low, U=high and W=where(assignment, high, low).

    Return metrics[draw, L/U/W, high/low/all, AP/AUROC] and
    pair[draw, L/U/W, HH/LL/positive_high_negative_low/positive_low_negative_high].
    Pair contributions use all positive-negative pairs as their denominator.
    Each tied pair contributes half a win. Larger scores indicate positives.
    Inputs use binary labels, finite FP64 score vectors and a Boolean gate matrix.
    """
    y = np.asarray(y)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    assignment = np.asarray(assignment)
    if y.ndim != 1 or not np.all((y == 0) | (y == 1)):
        raise ValueError("y must be a vector of binary labels")
    if low.shape != y.shape or high.shape != y.shape:
        raise ValueError("scores must be vectors aligned with y")
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        raise ValueError("scores must be finite")
    if assignment.ndim != 2 or assignment.shape[1] != len(y) or assignment.dtype != np.bool_:
        raise ValueError("assignment must be a Boolean matrix with one column per label")

    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    n_pos, n_neg = len(positive), len(negative)
    if min(n_pos, n_neg) < 2:
        raise ValueError("each class must have at least two samples")
    denominator = 2 * n_pos * n_neg
    metrics = np.empty((len(assignment), 3, 3, 2), dtype=np.float64)
    pair = np.empty((len(assignment), 3, 4), dtype=np.int64)

    for method, score in enumerate((low, high)):
        _endpoint(_ranks(score, positive, negative), assignment, metrics[:, method],
                  pair[:, method], n_pos, n_neg, denominator)
    mixed_ranks = _ranks(np.concatenate((low, high)),
                         np.concatenate((positive, positive + len(y))),
                         np.concatenate((negative, negative + len(y))))
    _switched(mixed_ranks, assignment, metrics, pair, n_pos, n_neg, denominator)
    return metrics, pair / denominator
