"""Small independent brute-force checks for P28d KSDD2 restoration."""

from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np

from tx_restore import analyze, enumerate_profile, profile, weights_for


def direct_ap(scores, positive):
    """Sort images and explicitly retain the precision at equal-score blocks."""
    ordered = sorted(zip(scores.tolist(), positive.tolist(), strict=True), reverse=True)
    total_positive = sum(positive.tolist())
    ap = Fraction(0)
    matched = block_positive = 0
    for j, (score, label) in enumerate(ordered, 1):
        matched += label
        block_positive += label
        if j == len(ordered) or score != ordered[j][0]:
            ap += Fraction(block_positive * matched, j * total_positive)
            block_positive = 0
    return ap


class RestoreTests(unittest.TestCase):
    def assert_exhaustion(self, w, g, positive):
        w, g = np.asarray(w, dtype=float), np.asarray(g, dtype=float)
        positive = np.asarray(positive, dtype=bool)
        span, scale = weights_for(len(w))
        denominator = span * int(positive.sum())
        candidate, rank = profile(w, g, positive, scale)
        expected_candidate = [i for i in range(len(w)) if not positive[i] and w[i] < g[i]]
        self.assertEqual(candidate.tolist(), expected_candidate)
        g_ap = direct_ap(g, positive)
        self.assertEqual(Fraction(rank.g_num, denominator), g_ap)
        for k, result in enumerate(enumerate_profile(rank, scale, denominator, int(positive.sum())), 1):
            brute = []
            for subset in combinations(expected_candidate, k):
                restored = w.copy()
                restored[list(subset)] = g[list(subset)]
                brute.append((direct_ap(restored, positive), subset))
            self.assertEqual(result.combinations, len(brute))
            self.assertEqual(result.above_g, sum(score > g_ap for score, _ in brute))
            self.assertEqual(result.equal_g, sum(score == g_ap for score, _ in brute))
            self.assertEqual(result.below_g, sum(score < g_ap for score, _ in brute))
            if brute:
                score, subset = min(brute)
                self.assertEqual(Fraction(result.minimum, denominator), score)
                self.assertEqual(tuple(candidate[list(result.positions)]), subset)
            else:
                self.assertIsNone(result.minimum)
                self.assertEqual(result.positions, ())

    def test_tied_edges_and_positive_changes(self):
        self.assert_exhaustion(
            [.75, .75, .5, .125, .75, .5, .75, .125, 0],
            [.875, .625, .5, .75, .875, .75, .375, .25, .125],
            [1, 1, 1, 0, 0, 0, 0, 0, 0],
        )

    def test_equal_minima_and_missing_triples(self):
        self.assert_exhaustion([.5, .5, .125, 0], [.5, .5, .25, .125], [1, 1, 0, 0])
        self.assert_exhaustion([.5, .5, .125, 0], [.5, .5, .125, 0], [1, 1, 0, 0])

    def test_independent_raw_and_merged_candidacy_and_image_ids(self):
        positive = np.array([True, False, True, False, False])
        raw_w = np.array([.5, .5 - 1e-8, .875, .25, .375])
        raw_g = np.array([.5, .5 + 1e-8, .875, .5, .375])
        states = np.array(['base', 'reordered'])
        ids = np.array(['A', 'B', 'C', 'D', 'E'])
        # The same rank profiles can restore different image IDs.
        perm = [0, 3, 2, 1, 4]
        w = np.stack((raw_w, raw_w[perm]))
        g = np.stack((raw_g, raw_g[perm]))
        scope = SimpleNamespace(ids=states, indices=np.arange(2),
                                rows=[dict(case=s, group='better') for s in states])
        expected = np.array([[[float(direct_ap(v, positive)), float(direct_ap(np.rint(v * 8) / 8, positive))]
                              for v in endpoints] for endpoints in zip(g, w, strict=True)])
        rows, unique, _ = analyze(scope, (g, w, expected, positive, ids))
        keyed = {(r['state'], r['reading'], r['restored']): r for r in rows}
        self.assertEqual(unique, dict(raw=1, merged_1_8=1))
        for state, merged_winner in (('base', 'D'), ('reordered', 'B')):
            self.assertEqual(keyed[state, 'raw', 1]['worst_image_ids'], 'B')
            self.assertEqual(keyed[state, 'merged_1_8', 1]['worst_image_ids'], merged_winner)
            self.assertEqual(keyed[state, 'raw', 2]['eligible'], 2)
            self.assertEqual(keyed[state, 'merged_1_8', 2]['eligible'], 1)
            self.assertEqual(keyed[state, 'merged_1_8', 2]['min_ap'], '')

    def test_many_small_tied_panels(self):
        rng = np.random.default_rng(42)
        positive = [1, 0, 0, 0, 1, 0, 0, 1, 0]
        for _ in range(30):
            w, g = rng.integers(0, 5, size=(2, len(positive)))
            self.assert_exhaustion(w, g, positive)


if __name__ == '__main__':
    unittest.main()
