from itertools import combinations
from unittest import TestCase
import numpy as np
from witnesses.local_score import choices


class Choice(TestCase):
    def test_max_order_including_ties(self):
        g = np.random.default_rng(284).integers(0, 7, (8, 10)).astype(float)
        idx = np.arange(1, 9)
        for m in (1, 3, 7, 8):
            xs = []
            for group in combinations(idx, m):
                xs.append(g[:, group].max(1).argmax())
            actual = np.bincount(xs, minlength=len(g)) / len(xs)
            np.testing.assert_allclose(actual, choices(g, idx, m))
