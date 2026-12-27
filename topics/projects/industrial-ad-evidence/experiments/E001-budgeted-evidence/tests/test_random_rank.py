"""Compare shuffled rank probabilities against joint exhaustive enumeration."""
from itertools import combinations
from math import comb
import unittest
import numpy as np
from thresholdless.random_rank import shuffled


class RandomRank(unittest.TestCase):
    def test_enumerated(self):
        rng = np.random.default_rng(435)
        for n in (6, 9):
            mat = rng.integers(-2, 3, (n, 2))
            neg = np.arange(n-3)
            pos = np.arange(n-3, n)
            for m in (1, 3, n-3):
                for b in (0, 1, n//2, n-1, n):
                    exact = shuffled(mat, n, neg, pos, b, m)
                    brute = np.zeros_like(exact)
                    for order in combinations(range(n), b):
                        a = np.isin(np.arange(n), order).astype(int)
                        s = mat[np.arange(n), a]
                        for ix in combinations(neg, m):
                            brute[np.arange(3), a[pos]] += s[pos] > max(s[list(ix)])
                    np.testing.assert_allclose(exact, brute/(comb(n,b)*comb(len(neg),m)), atol=1.e-14)
