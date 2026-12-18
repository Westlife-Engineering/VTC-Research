"""Micro-positive counts along the exact rational FPR axis."""

from fractions import Fraction
from operator import index

import numpy as np


def _ratio(numerator, denominator):
    numerator, denominator = index(numerator), index(denominator)
    if not 0 <= numerator <= denominator or denominator <= 0:
        raise ValueError("FPR must be a rational in [0, 1] with positive denominator")
    return numerator, denominator


def axis(normal_counts, extra=()):
    """Return sorted unique reduced FPR nodes i/n and the extra (p, q) nodes."""
    points = {Fraction(*_ratio(p, q)) for p, q in extra}
    for count in {index(n) for n in normal_counts}:
        if count <= 0:
            raise ValueError("normal counts must be positive")
        points.update(Fraction(i, count) for i in range(count + 1))
    points = sorted(points)
    max_int64 = np.iinfo(np.int64).max
    dtype = object if any(p.denominator > max_int64 for p in points) else np.int64
    return (
        np.array([p.numerator for p in points], dtype=dtype),
        np.array([p.denominator for p in points], dtype=dtype),
    )


def _normal_blocks(scores, labels, n_normal):
    """Find each ranked normal's tie block and counts before and within it."""
    rows, n = scores.shape
    order = np.argsort(scores, axis=1)[:, ::-1]
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    sorted_labels = labels[order]
    normals = sorted_labels == 0

    edges = np.ones((rows, n + 1), dtype=bool)
    edges[:, 1:-1] = sorted_scores[:, 1:] != sorted_scores[:, :-1]
    positions = np.arange(n + 1)
    starts = np.where(edges[:, :-1], positions[:-1], 0)
    stops = np.where(edges[:, 1:], positions[1:], n)
    np.maximum.accumulate(starts, axis=1, out=starts)
    np.minimum.accumulate(stops[:, ::-1], axis=1, out=stops[:, ::-1])
    starts = starts[normals].reshape(rows, n_normal)
    stops = stops[normals].reshape(rows, n_normal)

    fp = np.zeros((rows, n + 1), dtype=np.intp)
    tp = np.zeros_like(fp)
    np.cumsum(normals, axis=1, out=fp[:, 1:])
    np.cumsum(sorted_labels == 1, axis=1, out=tp[:, 1:])
    fp_before = np.take_along_axis(fp, starts, axis=1)
    tp_before = np.take_along_axis(tp, starts, axis=1)
    return (
        fp_before,
        np.take_along_axis(fp, stops, axis=1) - fp_before,
        tp_before,
        np.take_along_axis(tp, stops, axis=1) - tp_before,
    )


def evaluate(scores, labels, num, den):
    """Return float64 counts with shape (score rows, FPR nodes, left/right).

    Scores descend in each row. Scores tied across labels share a simultaneous
    FP and micro-TP increment. Label 0 is normal, 1 is micro, and 2 is another
    positive. Nodes may be in any order and may repeat.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    num = np.asarray(num, dtype=object)
    den = np.asarray(den, dtype=object)
    if scores.ndim != 2 or labels.shape != (scores.shape[1],):
        raise ValueError("scores must be a matrix with one label per column")
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("scores must be finite and labels must be 0, 1 or 2")
    if num.ndim != 1 or num.shape != den.shape:
        raise ValueError("num and den must be equal-length vectors")
    n_normal = int(np.count_nonzero(labels == 0))
    if n_normal == 0:
        raise ValueError("at least one normal is required")
    n_micro = np.count_nonzero(labels == 1)

    floor = np.empty(len(num), dtype=np.intp)
    fraction = np.empty(len(num), dtype=np.float64)
    has_remainder = np.empty(len(num), dtype=bool)
    for i, (p, q) in enumerate(zip(num, den)):
        p, q = _ratio(p, q)
        # Python integers keep the product exact even for large denominators.
        floor[i], remainder = divmod(n_normal * p, q)
        has_remainder[i] = remainder != 0
        fraction[i] = remainder / q

    shape = (len(scores), len(num), 2)
    if n_micro == 0 or len(scores) == 0 or len(num) == 0:
        return np.zeros(shape, dtype=np.float64)

    # The left block owns the last normal at or below an exact boundary.
    # The right block owns the first normal above it. Positive-only blocks
    # between those normals appear as jumps.
    left = np.maximum(floor - ~has_remainder, 0)
    right = np.minimum(floor, n_normal - 1)
    out = np.empty(shape, dtype=np.float64)
    batch_size = max(1, 65536 // max(scores.shape[1], len(num)))
    for start in range(0, len(scores), batch_size):
        batch = slice(start, start + batch_size)
        fp_before, fp_in_block, tp_before, tp_in_block = _normal_blocks(
            scores[batch], labels, n_normal
        )
        for side, normal_rank in enumerate((left, right)):
            fp_offset = (floor - fp_before[:, normal_rank]) + fraction
            weight = fp_offset / fp_in_block[:, normal_rank]
            out[batch, :, side] = tp_before[:, normal_rank] + weight * tp_in_block[:, normal_rank]
    out[:, (floor == 0) & ~has_remainder, 0] = 0
    out[:, floor == n_normal, 1] = n_micro
    return out
