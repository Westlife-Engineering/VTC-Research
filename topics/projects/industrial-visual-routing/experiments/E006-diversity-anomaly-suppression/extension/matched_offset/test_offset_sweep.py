"""Compare the incremental sweep with exact scoring from scratch on small products."""

import itertools
import unittest
from fractions import Fraction

import numpy as np

from offset_sweep import sweep


def _shifted(rows, doubled_offset):
    return [(2 * score + doubled_offset * high, label) for label, high, score in rows]


def _alarms(test, calibration, doubled_offset):
    cal = sorted(score for score, _ in _shifted(calibration, doubled_offset))
    index = (95 * len(cal) + 99) // 100 - 1
    return [score > cal[index] for score, _ in _shifted(test, doubled_offset)]


def _metrics(test, calibration, doubled_offset):
    shifted = _shifted(test, doubled_offset)
    positives = [score for score, label in shifted if label > 0]
    negatives = [score for score, label in shifted if label == 0]
    auc_wins_twice = sum(
        2 * (positive > negative) + (positive == negative)
        for positive in positives
        for negative in negatives
    )
    auc = Fraction(auc_wins_twice, 2 * len(positives) * len(negatives))

    ap = Fraction(0)
    count_above = 0
    positive_above = 0
    for _, group in itertools.groupby(sorted(shifted, reverse=True), key=lambda row: row[0]):
        block = list(group)
        block_positive = sum(label > 0 for _, label in block)
        count_above += len(block)
        positive_above += block_positive
        ap += Fraction(block_positive * positive_above, count_above)
    ap /= len(positives)

    alarms = _alarms(test, calibration, doubled_offset)
    detected = [label for (label, _, _), alarm in zip(test, alarms) if alarm]
    return float(ap), float(auc), detected.count(1), detected.count(0), sum(
        label > 0 for label in detected
    )


def _brute_sweep(labels, high, scores, cal_high, cal_scores):
    test = list(zip(map(int, labels), map(bool, high), map(int, scores)))
    calibration = [(0, bool(tier), int(score)) for tier, score in zip(cal_high, cal_scores)]

    events = {
        left_score - right_score
        for _, left_high, left_score in test
        for _, right_high, right_score in test
        if not left_high and right_high
    }
    alarm_candidates = {
        cal_score - score if tier else score - cal_score
        for _, tier, score in test
        for _, cal_tier, cal_score in calibration
        if tier != cal_tier
    }
    for offset in alarm_candidates:
        if _alarms(test, calibration, 2 * offset - 1) != _alarms(
            test, calibration, 2 * offset + 1
        ):
            events.add(offset)

    events = sorted(events)
    if not events:
        return events, [_metrics(test, calibration, 0)]

    # Probe the exact integer event and the midpoint of each open interval.
    offsets = [2 * events[0] - 1]
    for left, right in itertools.pairwise(events):
        offsets.extend((2 * left, left + right))
    offsets.extend((2 * events[-1], 2 * events[-1] + 1))
    return events, [_metrics(test, calibration, offset) for offset in offsets]


class OffsetSweepTest(unittest.TestCase):
    def check_sweep(self, labels, high, scores, cal_high, cal_scores, label_dtype=np.int8):
        inputs = (
            np.asarray(labels, dtype=label_dtype),
            np.asarray(high, dtype=np.bool_),
            np.asarray(scores, dtype=np.int64),
            np.asarray(cal_high, dtype=np.bool_),
            np.asarray(cal_scores, dtype=np.int64),
        )
        events, values = sweep(*inputs)
        expected_events, expected_values = _brute_sweep(*inputs)
        expected_values = np.asarray(expected_values)
        self.assertEqual(events.dtype, np.int64)
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(events.shape, (len(expected_events),))
        self.assertEqual(values.shape, (2 * len(expected_events) + 1, 5))
        np.testing.assert_array_equal(events, expected_events)
        np.testing.assert_allclose(values[:, :2], expected_values[:, :2], rtol=0, atol=1e-11)
        np.testing.assert_array_equal(values[:, 2:], expected_values[:, 2:])

    def test_exhaustive_two_test_two_calibration(self):
        for scores in itertools.product((-1, 0, 1), repeat=4):
            for tiers in itertools.product((False, True), repeat=4):
                self.check_sweep([0, 1], tiers[:2], scores[:2], tiers[2:], scores[2:])

    def test_simultaneous_rank_and_alarm_changes(self):
        # Eighteen calibration rows rank below two tied zeroes, one per tier.
        # At offset zero the tied test rows in both tiers are at the threshold.
        self.check_sweep(
            [0, 1, 2, 0, 1, 0, 1, 2, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 2, 4, 0, 0, 2, 2, 4],
            [0] * 10 + [1] * 10,
            [-1] * 9 + [0] + [-1] * 9 + [0],
        )

    def test_single_tier_and_no_events(self):
        self.check_sweep([0, 1, 2], [0, 0, 0], [0, 1, 1], [0], [1])
        self.check_sweep([0, 1, 2], [1, 1, 1], [0, 1, 1], [1], [1], np.int64)
        self.check_sweep([0, 1, 2], [0, 0, 0], [0, 1, 1], [1], [1])
        self.check_sweep([0, 1, 2], [1, 1, 1], [0, 1, 1], [0], [1])

    def test_large_integer_offsets_remain_distinct(self):
        limit = 1 << 60
        self.check_sweep(
            [0, 1, 0, 2, 0, 1, 2, 0],
            [0, 0, 0, 0, 1, 1, 1, 1],
            [limit, limit - 1, -limit, -limit + 1, -limit, -limit + 1, limit, limit - 1],
            [0, 1, 0, 1],
            [limit - 2, -limit + 2, -limit, limit],
        )

    def test_calibration_rank_below_maximum(self):
        for n in (19, 20, 21, 39, 40, 41):
            self.check_sweep(
                [0, 1, 2, 0, 1, 2],
                [0, 0, 0, 1, 1, 1],
                [0, 1, 2, 0, 1, 2],
                [i % 2 for i in range(n)],
                [min(i, 3) for i in range(n - 3)] + [4, 5, 9],
            )

    def test_random_mixed_blocks(self):
        rng = np.random.default_rng(8342)
        for trial in range(120):
            size = rng.integers(2, 15)
            cal_size = rng.integers(1, 26)
            self.check_sweep(
                [0, 1, *rng.integers(0, 3, size - 2)],
                rng.integers(0, 2, size),
                rng.integers(-6, 7, size),
                rng.integers(0, 2, cal_size),
                rng.integers(-6, 7, cal_size),
                label_dtype=np.int8 if trial % 2 == 0 else np.int64,
            )


if __name__ == "__main__":
    unittest.main()
