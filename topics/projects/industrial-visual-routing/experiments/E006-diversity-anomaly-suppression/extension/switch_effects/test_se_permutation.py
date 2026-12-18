import unittest

import numpy as np

from se_permutation import evaluate, permutations


class GatePermutations(unittest.TestCase):
    def setUp(self):
        self.group_ids = ["a", "b", "c", "d", "a", "c", "e", "d", "f", "d", "g", "h"]
        self.query = [{"group_id": g, "gold": i % 2, "micro": i % 3 == 0}
                      for i, g in enumerate(self.group_ids)]

    def test_whole_equal_size_groups_and_gate_frequencies(self):
        gate = np.array([True, True, False, True, False, True, False,
                         True, False, False, True, False])
        draws = permutations(self.query, "MVTec", "test", "capsule")
        self.assertEqual(draws.shape, (255, len(self.query)))
        self.assertEqual(draws.dtype, np.dtype("int64"))
        groups = [[i for i, value in enumerate(self.group_ids) if value == group]
                  for group in dict.fromkeys(self.group_ids)]
        group_slots = {tuple(g) for g in groups}
        self.assertTrue(any(draw[0] == 2 for draw in draws))
        for draw in draws:
            np.testing.assert_array_equal(np.sort(draw), np.arange(len(self.query)))
            self.assertEqual(gate[draw].sum(), gate.sum())
            for group in groups:
                self.assertIn(tuple(draw[group]), group_slots)

    def test_stable_phase_product_dataset_and_seed_streams_ignore_labels(self):
        def draw(dataset="MVTec", phase="cal", product="capsule", reps=50, seed=42,
                 query=self.query):
            return permutations(query, dataset, phase, product, reps=reps, seed=seed)

        expected = draw()
        unlabeled = [{"group_id": r["group_id"]} for r in self.query]
        flipped = [dict(r, gold=1 - r["gold"], micro=not r["micro"]) for r in self.query]
        np.testing.assert_array_equal(expected, draw(query=unlabeled))
        np.testing.assert_array_equal(expected, draw(query=flipped))
        np.testing.assert_array_equal(expected[:11], draw(reps=11))
        for key in ({"phase": "test"}, {"dataset": "VisA"}, {"product": "hazelnut"},
                    {"seed": 43}):
            self.assertFalse(np.array_equal(expected, draw(**key)), key)


def reference(cal, test, labels):
    """Evaluate a single realization by pair comparison and score thresholds."""
    cutoff = sorted(cal)[(95 * len(cal) + 99) // 100 - 1]
    positives, negatives = test[labels > 0], test[labels == 0]
    auc = np.mean([float(p > n) + 0.5 * float(p == n) for p in positives for n in negatives])
    ap = sum((positives >= score).sum() / (test >= score).sum() for score in positives)
    ap /= len(positives)
    budget = 0.05 * len(negatives)
    at_05 = 0.0
    for score in sorted(set(test), reverse=True):
        false_before = (negatives > score).sum()
        false_tied = (negatives == score).sum()
        if false_before + false_tied > budget:
            at_05 = (test[labels == 1] > score).sum()
            at_05 += (budget - false_before) / false_tied * (test[labels == 1] == score).sum()
            break
    return [*(np.count_nonzero(test[mask] > cutoff)
              for mask in (labels == 1, labels == 0, labels > 0)),
            auc, ap, at_05]


class ProductReadout(unittest.TestCase):
    def test_hand_calculated_ties_and_three_arrangements(self):
        cal_lo = np.array([0] * 19 + [3])
        cal_hi = np.array([2] * 19 + [3])
        test_lo = np.array([0, 1, 1, 2, 0])
        test_hi = np.full(5, 2)
        labels = np.array([0, 0, 1, 1, 2])
        cal_gate = np.array([False] * 19 + [True])
        test_gate = np.array([False, True, False, False, False])
        cal_perm = np.array([np.arange(20), [19, *range(1, 19), 0]])
        test_perm = np.array([np.arange(5), [0, 2, 1, 3, 4]])
        result = evaluate(cal_lo, cal_hi, test_lo, test_hi, cal_gate, test_gate, labels,
                          cal_perm, test_perm)

        # The second draw raises the calibration cutoff from 0 to 2.
        # A test score of 2 therefore stays below the strict alarm criterion.
        original = [2, 1, 2, .5, 53 / 90, .1]
        np.testing.assert_allclose(result[:, 0], [original] * 3)
        np.testing.assert_allclose(result[:, 1], [[0, 0, 0, .75, 13 / 15, 2],
                                                  [0, 0, 0, .5, 53 / 90, .1],
                                                  [2, 1, 2, .75, 13 / 15, 2]])

    def test_independent_reference_with_and_without_micro(self):
        rng = np.random.default_rng(921)
        cal_query = [{"group_id": i // 2} for i in range(21)]
        test_query = [{"group_id": i // 3} for i in range(63)]
        cal_perm = permutations(cal_query, "VisA", "cal", "pcb3", reps=10)
        test_perm = permutations(test_query, "VisA", "test", "pcb3", reps=10)
        cal_lo, cal_hi, test_lo, test_hi = (rng.integers(0, 4, size=n)
                                           for n in (21, 21, 63, 63))
        cal_gate, test_gate = (rng.integers(0, 2, size=n) for n in (21, 63))
        labels = rng.integers(0, 3, size=63)
        labels[:3] = [0, 1, 2]
        for gold in (labels, 2 * (labels > 0)):
            result = evaluate(cal_lo, cal_hi, test_lo, test_hi, cal_gate, test_gate, gold,
                              cal_perm, test_perm)
            self.assertEqual(result.shape, (3, 10, 6))
            self.assertTrue(np.issubdtype(result.dtype, np.floating))
            for i, (c, t) in enumerate(zip(cal_perm, test_perm, strict=True)):
                for j, (h_cal, h_test) in enumerate(
                    ((cal_gate[c], test_gate[t]), (cal_gate[c], test_gate), (cal_gate, test_gate[t]))
                ):
                    cal = np.where(h_cal, cal_hi, cal_lo)
                    test = np.where(h_test, test_hi, test_lo)
                    np.testing.assert_allclose(result[j, i], reference(cal, test, gold))
            if not (gold == 1).any():
                np.testing.assert_array_equal(result[:, :, [0, 5]], np.zeros((3, 10, 2)))


if __name__ == "__main__":
    unittest.main()
