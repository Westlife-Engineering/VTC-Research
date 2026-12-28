import unittest

import numpy as np

from lt import product_direction as pd


class Direction(unittest.TestCase):
    def setUp(self):
        self.ix = np.arange(4).repeat(2)
        self.pos = np.array([True, False]*4)
        self.hi = np.array([True, False, True, False])
        self.w = pd.weights(self.hi, 80)

    def run_scores(self, values, neg=None):
        return pd.directions(self.ix, self.pos, ~self.pos if neg is None else neg,
                             np.array(values, dtype=float), self.w)

    def test_spurious_perfect(self):
        v, details = self.run_scores(self.hi[self.ix])
        self.assertTrue(np.all(v["HL"] == 1))
        self.assertTrue(np.all(v["LH"] == 0))
        self.assertTrue(np.all(v["signed"] == 1))
        self.assertEqual([r["pairs"] for r in details], [4]*4)
        self.assertEqual([r["ties"] for r in details], [0, 0, 4, 4])
        self.assertTrue(np.all(v["HH"] == .5))
        self.assertTrue(np.all(v["LL"] == .5))

    def test_swap(self):
        values = np.array([1, -2, 1, 3, -1, 4, 2, 0])
        first = self.run_scores(values)[0]
        self.w = {"H":self.w["L"], "L":self.w["H"]}
        last = self.run_scores(values)[0]
        np.testing.assert_array_equal(first["absolute"], last["absolute"])
        np.testing.assert_array_equal(first["signed"], -last["signed"])
        self.assertEqual(first["HL"][0], .25)
        self.assertEqual(first["LH"][0], .5)

    def test_weak_negative_support(self):
        negative = ~self.pos & (self.ix != 3)
        v, detail = self.run_scores(self.pos, negative)
        info = pd.interval(v["HL"])
        self.assertEqual(info["value"], 1)
        self.assertEqual(info["draws"], np.count_nonzero(self.w["L"][1:, 1]))
        self.assertLess(info["draws"], 80)
        v, detail = self.run_scores(self.pos, ~self.pos & self.hi[self.ix])
        self.assertEqual(pd.interval(v["signed"]), dict(value=None, lo=None, hi=None, draws=0))
        self.assertEqual(detail[0]["pairs"], 0)
        self.assertEqual(pd.interval(v["LH"])["draws"], 80)

    def test_group_draws(self):
        np.testing.assert_array_equal(self.w["H"], pd.weights(self.hi, 80)["H"])
        for v in self.w.values():
            self.assertTrue(np.all(v.sum(1) == 2))
        with self.assertRaisesRegex(ValueError, "support"):
            pd.weights(np.ones(4, dtype=bool))

    def test_fixed_membership(self):
        import csv
        with (pd.EXP/"results/scale_prior_mix.csv").open() as f:
            names = [r["product"] for r in csv.DictReader(f)]
        self.assertEqual(pd.split(names).sum(), 9)
        with self.assertRaisesRegex(ValueError, "coverage"):
            pd.split(names[:-1])

