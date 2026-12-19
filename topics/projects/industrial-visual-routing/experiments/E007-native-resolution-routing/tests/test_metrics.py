"""AUROC and AP in NumPy against their definitions written as plain loops, with many ties."""
from __future__ import annotations

import unittest

import numpy as np

from e007 import metrics


def brute_auroc(labels, scores):
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    wins = sum(1 for p in positive for n in negative if p > n)
    ties = sum(1 for p in positive for n in negative if p == n)
    return (wins + 0.5 * ties) / (len(positive) * len(negative))


def brute_ap(labels, scores):
    """Sum of recall steps times the precision at each threshold (the definition scikit-learn uses)."""
    total = sum(labels)
    area, previous = 0.0, 0.0
    for threshold in sorted(set(scores), reverse=True):
        hit = [i for i, s in enumerate(scores) if s >= threshold]
        tp = sum(1 for i in hit if labels[i])
        recall = tp / total
        area += (recall - previous) * tp / len(hit)
        previous = recall
    return area


class Metrics(unittest.TestCase):
    def test_against_plain_loops_with_ties(self):
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(400):
            n = int(rng.integers(3, 60))
            labels = (rng.random(n) < 0.4).astype(int)
            if labels.sum() in (0, n):
                continue
            for decimals in (0, 1, 6):
                scores = np.round(rng.normal(size=n), decimals)
                worst = max(worst, abs(metrics.roc_auc_score(labels, scores) - brute_auroc(labels.tolist(), scores.tolist())))
                worst = max(worst, abs(metrics.average_precision_score(labels, scores) - brute_ap(labels.tolist(), scores.tolist())))
        self.assertLess(worst, 1e-12)

    def test_degenerate_inputs_are_refused_or_exact(self):
        self.assertEqual(metrics.roc_auc_score([0, 1], [0.0, 1.0]), 1.0)
        self.assertEqual(metrics.roc_auc_score([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(metrics.roc_auc_score([1, 0], [0.0, 1.0]), 0.0)
        self.assertEqual(metrics.average_precision_score([0, 0, 1], [0.1, 0.9, 0.9]), 0.5)  # one tie block: 1 of 2 right
        with self.assertRaises(AssertionError):
            metrics.roc_auc_score([1, 1], [0.1, 0.2])
        with self.assertRaises(AssertionError):
            metrics.average_precision_score([0, 0], [0.1, 0.2])

    def test_average_ranks_give_tied_scores_one_rank(self):
        self.assertEqual(metrics.average_ranks(np.array([0.3, 0.1, 0.3, 0.2])).tolist(), [3.5, 1.0, 3.5, 2.0])


if __name__ == "__main__":
    unittest.main()
