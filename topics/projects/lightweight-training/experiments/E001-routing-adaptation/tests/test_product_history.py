import unittest

import numpy as np

from lt.product_history import direct


class ProductHistory(unittest.TestCase):
    def test_credit_partition(self):
        rng = np.random.default_rng(7)
        for n, m in ((1, 3), (13, 9), (41, 52)):
            a, b = (rng.integers(-2, 3, k) for k in (n, m))
            w, t, total = direct(a, b)
            self.assertEqual(total, n*m)
            self.assertEqual(w, (a[:, None] > b).sum())
            self.assertEqual(t, (a[:, None] == b).sum())
            self.assertEqual(direct(b, a), (total-w-t, t, total))

    def test_no_support(self):
        for b in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                direct(np.array([1]), np.array(b))

