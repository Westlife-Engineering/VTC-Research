from itertools import combinations
from math import comb
import numpy as np
import unittest
from witnesses.transitions import change, edges


class Exchange(unittest.TestCase):
    def test_paths(self):
        for k in range(1, 8):
            for kind in ("add", "swap"):
                a, b, ref = edges(k, kind)
                pairs = set(zip(a, b))
                self.assertEqual(len(pairs), len(a))
                for u, v, j in zip(a + 1, b + 1, ref):
                    self.assertEqual(u.bit_count(), k)
                    self.assertEqual(v.bit_count(), k + (kind == "add"))
                    self.assertEqual(v & ~u, 1 << j)
                    if kind == "swap":
                        self.assertIn((v - 1, u - 1), pairs)

    def test_common_normals(self):
        rng = np.random.default_rng(971)
        x, y = rng.integers(0, 5, size=(2, 7, 9)) > 0
        for m in (1, 3, 8):
            gain, loss, w = change(x, y, m)
            gt = np.zeros((7, 9))
            hits = np.zeros(7)
            miss = np.zeros(7)
            for j in combinations(range(9), m):
                u = x[:, j].all(1)
                v = y[:, j].all(1)
                hits += v & ~u
                miss += u & ~v
                for i in np.flatnonzero(u != v):
                    col = [t for t in j if x[i, t] != y[i, t]]
                    gt[i, col] += (1 if v[i] else -1) / len(col)
            np.testing.assert_allclose(gain, hits / comb(9, m), atol=1e-12)
            np.testing.assert_allclose(loss, miss / comb(9, m), atol=1e-12)
            np.testing.assert_allclose(w, gt / comb(9, m), atol=1e-12)
