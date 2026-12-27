from unittest import TestCase
from itertools import combinations
import numpy as np
from witnesses.repeat import evaluate_half


class TestRepeat(TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(23)
        for x in [rng.integers(0, 4, size=(13, 6)), np.zeros((4, 6)), np.eye(6)]:
            result = evaluate_half(x, {"max": x, "count": x})
            for key in result:
                count = np.zeros(len(x))
                held = []
                for ix in combinations(range(6), 3):
                    left = np.array(ix)
                    right = np.setdiff1d(np.arange(6), left)
                    v = x[:, left].max(1) if key == "max" else x[:, left].sum(1)
                    w = v == v.max()
                    count += w / w.sum()
                    held.append(x[w][:, right].max(1).mean())
                np.testing.assert_allclose(result[key]["weight"], count / count.sum())
                self.assertAlmostEqual(result[key]["held_max"], np.mean(held))
