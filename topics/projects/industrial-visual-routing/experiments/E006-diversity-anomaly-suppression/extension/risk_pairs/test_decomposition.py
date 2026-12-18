"""Synthetic checks for the P15b product AUROC decomposition."""
from itertools import combinations
import unittest

import numpy as np

from decomposition import ProductAUROC, risk_contributions


ATOL = 2.e-14


def _probability(n, seed):
    gap = np.random.default_rng(seed).uniform(-1., 1., size=(n, 19))
    gap -= gap.mean(axis=1, keepdims=True)
    gap /= np.abs(gap).max(axis=1, keepdims=True)
    return (1. + gap) / 19, (1. - gap) / 19


def _enumerate_pairs(scores, label, risk, probability):
    """Sum over draws from both endpoints of each cross-label pair."""
    wins = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=int)
    for i in np.flatnonzero(label):
        for j in np.flatnonzero(~label):
            left, right = scores[i, :, None], scores[j, None, :]
            win = (left > right) + 0.5 * (left == right)
            cell = (int(risk[i]), int(risk[j]))
            counts[cell] += 1
            wins[cell] += np.sum(win * probability[i, :, None] * probability[j, None, :])
    return counts, wins


def _probabilities_for_paths(risk, plus, minus):
    center = np.full_like(plus, 1. / 19)
    high = risk[:, None]
    return {
        'center': center,
        'static_plus': plus,
        'static_minus': minus,
        'forward': np.where(high, plus, minus),
        'reverse': np.where(high, minus, plus),
        'high_plus': np.where(high, plus, center),
        'high_minus': np.where(high, minus, center),
        'low_plus': np.where(high, center, plus),
        'low_minus': np.where(high, center, minus),
    }


class DecompositionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261217)
        self.scores = rng.integers(-8, 7, size=(6, 19)).astype(np.float64)
        self.label = np.array([True, False, True, False, True, False])
        self.risk = np.array([True, True, False, False, True, False])
        self.plus, self.minus = _probability(len(self.label), 42)
        self.product = ProductAUROC(self.scores, self.label)
        self.law = self.product.law(self.plus, self.minus)

    def assertClose(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0.)

    def test_all_routes_against_exhaustive_pairs(self):
        risk = self.risk
        actual = self.law.decompose(risk)
        self.assertEqual(9, actual.total_pair_count)
        self.assertEqual(9, actual.pair_count.sum())
        self.assertEqual([[2, 1], [4, 2]], actual.pair_count.tolist())
        expected = {}
        for path, probability in _probabilities_for_paths(risk, self.plus, self.minus).items():
            with self.subTest(path=path):
                count, wins = _enumerate_pairs(self.scores, self.label, risk, probability)
                np.testing.assert_array_equal(actual.pair_count, count)
                self.assertClose(actual.pair_auc[path], wins / count)
                self.assertClose(actual.contribution[path], wins / count.sum())
                self.assertClose(actual.total[path], wins.sum() / count.sum())
                expected[path] = wins

        for side in ('high', 'low'):
            difference = expected[f'{side}_plus'] - expected[f'{side}_minus']
            self.assertClose(actual.single_sided_delta[side], difference / actual.pair_count)
            self.assertClose(actual.single_sided_contribution[side], difference / actual.total_pair_count)

        high = actual.single_sided_contribution['high']
        low = actual.single_sided_contribution['low']
        self.assertClose(actual.contribution['static_plus'] - actual.contribution['static_minus'], high + low)
        self.assertClose(actual.contribution['forward'] - actual.contribution['reverse'], high - low)
        self.assertClose(self.law.contributions(risk), [high.sum(), low.sum()])

    def test_all_equal_frequency_masks_and_batched_laws(self):
        n = len(self.risk)
        subsets = list(combinations(range(n), self.risk.sum()))
        mask = np.zeros((len(subsets), n), dtype=bool)
        for row, subset in zip(mask, subsets, strict=True):
            row[list(subset)] = True
        other_plus, other_minus = _probability(n, 577)
        other_law = self.product.law(other_plus, other_minus)
        expected = np.empty((len(mask), 2, 2))
        for k, risk in enumerate(mask):
            for j, (plus, minus) in enumerate(((self.plus, self.minus), (other_plus, other_minus))):
                probability = _probabilities_for_paths(risk, plus, minus)
                for side, name in enumerate(('high', 'low')):
                    _, upper = _enumerate_pairs(self.scores, self.label, risk, probability[f'{name}_plus'])
                    _, lower = _enumerate_pairs(self.scores, self.label, risk, probability[f'{name}_minus'])
                    expected[k, j, side] = (upper - lower).sum() / self.product.total_pair_count

        index = np.random.default_rng(314).integers(len(mask), size=4095)
        deltas = np.column_stack((self.law.image_delta, other_law.image_delta))
        self.assertClose(risk_contributions(mask[index], deltas), expected[index])
        self.assertClose(self.law.contributions(mask[index]), expected[index, 0])
        self.assertClose(risk_contributions(mask[0], deltas), expected[0])

    def test_deterministic_scores_preserve_double_precision_ties(self):
        # Every endpoint of an image has its known scalar score. Routing cannot change it.
        selected = np.array([np.nextafter(1., 2.), 1., 0., -0., 2., 3.])
        scores = np.broadcast_to(selected[:, None], self.scores.shape)
        law = ProductAUROC(scores, self.label).law(self.plus, self.minus)
        result = law.decompose(self.risk)
        pairs = selected[self.label, None] - selected[None, ~self.label]
        self.assertEqual(4.5 / 9, np.mean((pairs > 0) + 0.5 * (pairs == 0)))
        for auc in result.total.values():
            self.assertClose(auc, 4.5 / 9)
        self.assertClose(law.image_delta, np.zeros(len(self.label)))

    def test_empty_risk_group_and_single_class(self):
        for high in (False, True):
            with self.subTest(high=high):
                risk = np.full(len(self.risk), high, dtype=bool)
                result = self.law.decompose(risk)
                empty = result.pair_count == 0
                self.assertEqual(3, empty.sum())
                self.assertEqual(9, result.pair_count[int(high), int(high)])
                for path in result.pair_auc:
                    self.assertTrue(np.isnan(result.pair_auc[path][empty]).all())
                    np.testing.assert_array_equal(result.contribution[path][empty], np.zeros(3))
                self.assertEqual(0., self.law.contributions(risk)[int(high)])

        # All positive or all negative has no cross-label denominator.
        for positive in (False, True):
            label = np.full(len(self.label), positive, dtype=bool)
            law = ProductAUROC(self.scores, label).law(self.plus, self.minus)
            result = law.decompose(self.risk)
            self.assertEqual(0, result.total_pair_count)
            self.assertFalse(result.pair_count.any())
            self.assertTrue(all(np.isnan(auc) for auc in result.total.values()))
            self.assertTrue(all(np.isnan(value).all() for value in result.contribution.values()))
            self.assertTrue(np.isnan(law.contributions(self.risk)).all())

    def test_input_validation_and_uniform_control(self):
        with self.assertRaisesRegex(ValueError, 'float64'):
            ProductAUROC(self.scores.astype(np.float32), self.label)
        with self.assertRaisesRegex(ValueError, 'sum to one'):
            self.product.law(self.plus * 2, self.minus)
        with self.assertRaisesRegex(ValueError, 'uniform center'):
            self.product.law(self.plus, self.plus)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            self.law.decompose(self.risk.astype(int))

        center = np.full_like(self.plus, 1. / 19)
        law = self.product.law(center, center)
        result = law.decompose(self.risk)
        np.testing.assert_array_equal(law.image_delta, np.zeros(len(self.label)))
        for path in result.pair_auc:
            self.assertClose(result.pair_auc[path], result.pair_auc['center'])


if __name__ == '__main__':
    unittest.main()
