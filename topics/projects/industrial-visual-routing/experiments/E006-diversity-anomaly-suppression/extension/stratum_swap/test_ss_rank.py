"""Independent, exhaustive small-sample checks for the assignment ranks."""

import itertools
import unittest

import numpy as np

from ss_rank import evaluate


def _reference(y, low, high, assignments):
    metrics = np.empty((len(assignments), 3, 3, 2))
    pairs = np.zeros((len(assignments), 3, 4))
    region = {(True, True): 0, (False, False): 1, (True, False): 2, (False, True): 3}
    pair_count = np.count_nonzero(y == 1) * np.count_nonzero(y == 0)
    for draw, assignment in enumerate(assignments):
        for method, score in enumerate((low, high, np.where(assignment, high, low))):
            for side, included in enumerate((assignment, ~assignment, np.ones_like(assignment))):
                positives = np.flatnonzero(included & (y == 1))
                negatives = np.flatnonzero(included & (y == 0))
                ap_sum = 0.0
                win_sum = 0.0
                for p in positives:
                    at_or_above = included & (score >= score[p])
                    ap_sum += np.count_nonzero(at_or_above & (y == 1)) / np.count_nonzero(at_or_above)
                    for n in negatives:
                        win = 1.0 if score[p] > score[n] else 0.5 if score[p] == score[n] else 0.0
                        win_sum += win
                        if side == 2:
                            pairs[draw, method, region[assignment[p], assignment[n]]] += win
                metrics[draw, method, side] = ap_sum / len(positives), win_sum / (len(positives) * len(negatives))
    return metrics, pairs / pair_count


def _assignments(y):
    for bits in itertools.product((False, True), repeat=len(y)):
        mask = np.array(bits)
        if all(np.any(mask & (y == label)) and np.any(~mask & (y == label)) for label in (0, 1)):
            yield mask


class RankTest(unittest.TestCase):
    def assert_matches_reference(self, y, low, high, assignment):
        expected_metrics, expected_pair = _reference(y, low, high, assignment)
        actual_metrics, actual_pair = evaluate(y, low, high, assignment)
        np.testing.assert_allclose(actual_metrics, expected_metrics, rtol=0, atol=2e-15)
        np.testing.assert_allclose(actual_pair, expected_pair, rtol=0, atol=2e-15)
        np.testing.assert_allclose(actual_pair.sum(axis=-1), actual_metrics[:, :, 2, 1],
                                   rtol=0, atol=2e-15)

    def test_exhaustive_valid_assignments(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        assignment = np.array(list(_assignments(y)))
        self.assertEqual(assignment.shape, (36, 6))
        left = np.array([2.0, 1.0, 3.0, 2.0, 0.0, 2.0])
        right = np.array([3.0, 2.0, 0.0, 1.0, 2.0, 3.0])
        for low, high in ((left, right), (left, left), (right, left),
                          (np.zeros(6), np.zeros(6)), (-left, right + 10.0),
                          (np.arange(6, dtype=float), np.arange(6, dtype=float)[::-1])):
            with self.subTest(low=low, high=high):
                self.assert_matches_reference(y, low, high, assignment)

    def test_strided_assignment_blocks_and_fine_ties(self):
        y = np.array([True, False, True, False, False, True, False])
        assignment = np.tile(np.array(list(_assignments(y))), (7, 1))[::-2]
        self.assertGreater(len(assignment), 256)
        low = np.array([0.0, -0.0, 1.0, 1.0, 2.0, 2.0, -2.0])
        high = low + np.array([0., 0., 0., 2. ** -51, 0., -2. ** -51, 0.])
        self.assert_matches_reference(y, low, high, assignment)
        self.assert_matches_reference(y, low.astype(np.float32), high.astype(np.float32), assignment)

    def test_invalid_inputs(self):
        y = np.array([1, 0, 1, 0])
        score = np.arange(4)
        valid = np.array([[True, True, False, False]])
        for labels, low, high, assignment in (
            ([1, 2, 1, 0], score, score, valid),
            (y, score[:-1], score, valid),
            (y, score, np.full(4, np.nan), valid),
            (y, score, score, valid.astype(int)),
            (y, score, score, valid[:, :-1]),
            (y, score, score, np.array([[True, False, True, False]])),
        ):
            with self.subTest(labels=labels, low=low, high=high, assignment=assignment):
                with self.assertRaises(ValueError):
                    evaluate(labels, low, high, assignment)


if __name__ == "__main__":
    unittest.main()
