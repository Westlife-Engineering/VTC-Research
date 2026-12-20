"""Small exact reference checks for the retrospective development dashboard."""
import math
import unittest

import numpy as np

from curve_metrics import metrics, decompose


class DesignMetrics(unittest.TestCase):
    def test_score_ties_and_strict_cut(self):
        result = metrics(np.array([0., 0., 2., -1.]), np.array([True, False, True, False]))
        self.assertEqual((result["tp"], result["fp"], result["equal"]), (1, 0, 2))
        self.assertEqual(result["accuracy"], .75)
        self.assertEqual(result["auroc"], .875)
        self.assertAlmostEqual(result["ap"], .5 + 1/3)

    def test_imbalanced_all_negative(self):
        out = metrics(np.array([-1.] * 100), np.array([True] + [False]*99))
        self.assertEqual(out["accuracy"], .99)
        self.assertEqual(out["balanced_accuracy"], .5)
        self.assertEqual(out["ap"], .01)
        self.assertEqual(out["auroc"], .5)

    def test_brute_ranking(self):
        rng = np.random.default_rng(42)
        for size in (3, 8, 19, 50):
            x = rng.integers(-3, 4, size)
            y = x % 2 == 1
            y[0], y[-1] = True, False
            v = metrics(x, y)
            diff = x[y, None] - x[None, ~y]
            self.assertAlmostEqual(v["auroc"], np.mean(diff > 0) + .5*np.mean(diff == 0))
            self.assertAlmostEqual(v["ap"], np.mean([y[x >= score].mean() for score in x[y]]))

    def test_separate_normal_and_visible_scores(self):
        data = np.array([[-4., -2.], [-1., 3.]])
        truth = np.array([[False, False], [True, False]])
        grid = metrics(data, truth)
        maximum = metrics(data.max(axis=1), truth.any(axis=1))
        self.assertEqual(grid["sensitivity"], 0.)
        self.assertEqual(maximum["accuracy"], 1.)

    def test_contribution_denominator(self):
        target = np.array([[False, True], [False, False]])
        terms = decompose(np.zeros_like(target, dtype=float), target, 20)
        self.assertAlmostEqual(terms["positive_bce_contribution"], 5 * math.log(2.))
        self.assertAlmostEqual(terms["negative_bce_contribution"], .75 * math.log(2.))
        self.assertAlmostEqual(terms["mean_negative_bce"], math.log(2.))
        result = decompose(np.array([[-500., -500.], [900., -1e3]]), target, 20.)
        self.assertAlmostEqual(result["positive_bce_contribution"], 2500.)
        self.assertAlmostEqual(result["negative_bce_contribution"], 225.)

    def test_reject_undefined_metrics(self):
        for scores, target in [([1.], [True]), ([1., math.inf], [False, True]),
                               ([], []), ([1., 2.], [0, 1]), ([1.], [True, False])]:
            with self.assertRaises(ValueError):
                metrics(np.asarray(scores), np.asarray(target))
