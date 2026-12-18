"""Exact event enumeration for a common additive offset on the high tier."""

import numpy as np


def _validate_inputs(labels, high, scores, cal_high, cal_scores):
    for name, array, dtypes in (
        ("labels", labels, (np.int8, np.int64)),
        ("high", high, (np.bool_,)),
        ("scores", scores, (np.int64,)),
        ("cal_high", cal_high, (np.bool_,)),
        ("cal_scores", cal_scores, (np.int64,)),
    ):
        if not isinstance(array, np.ndarray) or array.ndim != 1 or array.dtype.type not in dtypes:
            raise ValueError(f"{name} must be a one-dimensional array with the specified dtype")

    if not (labels.size == high.size == scores.size):
        raise ValueError("test arrays must have the same length")
    if cal_high.size != cal_scores.size or cal_scores.size == 0:
        raise ValueError("calibration arrays must have the same positive length")
    if np.any((labels < 0) | (labels > 2)) or not (np.any(labels == 0) and np.any(labels > 0)):
        raise ValueError("labels must be in {0, 1, 2} and include normal and anomalous items")
    for array in (scores, cal_scores):
        if np.any((array < -(1 << 60)) | (array > (1 << 60))):
            raise ValueError("scores must be within [-2**60, 2**60]")


def _score_blocks(scores, labels):
    values, inverse, size = np.unique(scores, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse[labels > 0], minlength=values.size)
    return values[::-1], size[::-1], positives[::-1]


def _rank_start(low_size, low_positive, high_size, high_positive):
    # At the far left all low-tier blocks precede all high-tier blocks.
    size = np.concatenate((low_size, high_size))
    positive = np.concatenate((low_positive, high_positive))
    negative = size - positive
    cum_size = np.cumsum(size, dtype=np.int64)
    cum_positive = np.cumsum(positive, dtype=np.int64)
    cum_negative = cum_size - cum_positive

    ap = np.sum(positive.astype(np.longdouble) * cum_positive / cum_size)
    num_positive = cum_positive[-1]
    num_negative = cum_negative[-1]
    auc_twice = np.sum(
        positive * (2 * (num_negative - cum_negative) + negative), dtype=np.int64
    )
    return ap, auc_twice, num_positive, num_negative


def _rank_changes(low_blocks, high_blocks):
    low_scores, low_size, low_positive = low_blocks
    high_scores, high_size, high_positive = high_blocks
    crossings = low_scores[:, None] - high_scores[None, :]

    # A crossing has only two tied blocks because scores are distinct within each tier.
    # Their combined prefix contains every item at or above their common score.
    prefix_size = (
        np.cumsum(low_size, dtype=np.int64)[:, None]
        + np.cumsum(high_size, dtype=np.int64)[None, :]
    ).astype(np.longdouble)
    prefix_positive = (
        np.cumsum(low_positive, dtype=np.int64)[:, None]
        + np.cumsum(high_positive, dtype=np.int64)[None, :]
    ).astype(np.longdouble)
    low_size = low_size[:, None]
    high_size = high_size[None, :]
    low_positive = low_positive[:, None]
    high_positive = high_positive[None, :]

    # AP numerator changes from low-first to tied, and from tied to high-first.
    # The factored precision differences keep small rank changes accurate.
    ap_to_tie = low_positive * (
        high_positive * prefix_size - prefix_positive * high_size
    ) / (prefix_size * (prefix_size - high_size))
    ap_from_tie = high_positive * (
        prefix_positive * low_size - low_positive * prefix_size
    ) / (prefix_size * (prefix_size - low_size))
    auc_to_tie_twice = high_positive * low_size - low_positive * high_size
    return crossings.ravel(), ap_to_tie.ravel(), ap_from_tie.ravel(), auc_to_tie_twice.ravel()


def _alarm_transitions(labels, scores, same_cal, opposite_cal, rank, high):
    needed = rank - np.searchsorted(same_cal, scores, side="left")
    changing = (needed > 0) & (needed <= opposite_cal.size)
    initial_alarm = needed <= 0

    # A low row stops alarming at equality. A high row starts just after it.
    if not high:
        initial_alarm |= changing
    initial = np.bincount(labels[initial_alarm], minlength=3)
    events = scores[changing] - opposite_cal[needed[changing] - 1]
    if high:
        events = -events
    return initial, events, labels[changing]


def sweep(
    labels: np.ndarray,
    high: np.ndarray,
    scores: np.ndarray,
    cal_high: np.ndarray,
    cal_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep one product over all real additive offsets on its high tier.

    Return increasing int64 events and float64 rows in the order
    (ap, auroc, micro_tp, fp, tp). Row 2*i+1 is event i and its neighboring
    even rows are the preceding and following open intervals.
    """
    _validate_inputs(labels, high, scores, cal_high, cal_scores)

    low_blocks = _score_blocks(scores[~high], labels[~high])
    high_blocks = _score_blocks(scores[high], labels[high])
    ap, auc_twice, num_positive, num_negative = _rank_start(
        low_blocks[1], low_blocks[2], high_blocks[1], high_blocks[2]
    )
    crossings, ap_to_tie, ap_from_tie, auc_to_tie_twice = _rank_changes(
        low_blocks, high_blocks
    )

    low_cal = np.sort(cal_scores[~cal_high])
    high_cal = np.sort(cal_scores[cal_high])
    rank = cal_scores.size - cal_scores.size // 20  # ceil(0.95 * size)
    low_initial, leaving, leaving_labels = _alarm_transitions(
        labels[~high], scores[~high], low_cal, high_cal, rank, False
    )
    high_initial, entering, entering_labels = _alarm_transitions(
        labels[high], scores[high], high_cal, low_cal, rank, True
    )
    initial_alarms = low_initial + high_initial

    events, indices = np.unique(
        np.concatenate((crossings, leaving, entering)), return_inverse=True
    )
    cross_index, leave_index, enter_index = np.split(
        indices, (crossings.size, crossings.size + leaving.size)
    )
    values = np.empty((2 * events.size + 1, 5), dtype=np.float64)
    left = values[0]
    at = values[1::2]
    after = values[2::2]

    ap_step = np.zeros(events.size, dtype=np.longdouble)
    ap_exit = np.zeros_like(ap_step)
    np.add.at(ap_step, cross_index, ap_to_tie)
    np.add.at(ap_exit, cross_index, ap_from_tie)
    ap_open = ap + np.cumsum(ap_step + ap_exit)
    left[0] = ap / num_positive
    at[:, 0] = (ap_open - ap_exit) / num_positive
    after[:, 0] = ap_open / num_positive

    auc_step = np.zeros(events.size, dtype=np.int64)
    np.add.at(auc_step, cross_index, auc_to_tie_twice)
    auc_open = auc_twice + 2 * np.cumsum(auc_step)
    auc_scale = 2 * int(num_positive) * int(num_negative)
    left[1] = auc_twice / auc_scale
    at[:, 1] = (auc_open - auc_step) / auc_scale
    after[:, 1] = auc_open / auc_scale

    # Count labels 1, 0 and any positive in the three alarm columns.
    for column, first_label, stop_label in ((2, 1, 2), (3, 0, 1), (4, 1, 3)):
        leave_mask = (leaving_labels >= first_label) & (leaving_labels < stop_label)
        enter_mask = (entering_labels >= first_label) & (entering_labels < stop_label)
        drops = np.bincount(leave_index[leave_mask], minlength=events.size)
        rises = np.bincount(enter_index[enter_mask], minlength=events.size)
        initial = initial_alarms[first_label:stop_label].sum()
        alarm_open = initial + np.cumsum(rises - drops)
        left[column] = initial
        at[:, column] = alarm_open - rises
        after[:, column] = alarm_open

    return events, values
