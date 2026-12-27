"""Synthetic enumeration only. No manifests, model or device required."""

from fractions import Fraction
from itertools import product
from math import ceil
import unittest

import numpy as np

from oracle_core import combine, curves


def _sky(vectors):
    # Independent quadratic check. Smaller FP, larger TP and tiny TP are better.
    values = set(vectors)
    good = [v for v in values if not any(
        a <= v[0] and b >= v[1] and c >= v[2] and (a, b, c) != v
        for a, b, c in values)]
    return sorted(good, key=lambda v: (v[0], -v[1], -v[2]))


def _enumerate(cal, query, labels, tiny):
    def threshold(samples):
        return sorted(samples)[ceil(Fraction(19 * len(samples), 20)) - 1]

    def counts(bits):
        return (sum(1 for hit, y in zip(bits, labels) if hit and not y),
                sum(1 for hit, y in zip(bits, labels) if hit and y),
                sum(1 for hit, z in zip(bits, tiny) if hit and z))

    def assignments(rows):
        # Equal actions on a row have exactly the same downstream effect.
        return product(*(set(row) for row in rows))

    fixed, calls = [], []
    for i in range(cal.shape[1]):
        cut = threshold(cal[:, i])
        col = [score > cut for score in query[:, i]]
        calls.append(col)
        fixed.append((*counts(col), f"arm:{i}"))
    decision = _sky(counts(bits) for bits in assignments(zip(*calls)))
    mixed = {}
    for selected in assignments(cal):
        cut = threshold(selected)
        vectors = mixed.setdefault(cut, set())
        for scores in assignments(query):
            vectors.add(counts([score > cut for score in scores]))
    return fixed, decision, mixed


class TestCurves(unittest.TestCase):
    def check_exact(self, cal, query, labels, tiny):
        c = np.asarray(cal, dtype=np.float64)
        q = np.asarray(query, dtype=np.float64).reshape(-1, c.shape[1])
        y, t = np.asarray(labels, dtype=bool), np.asarray(tiny, dtype=bool)
        for arr in (c, q, y, t):
            arr.setflags(write=False)
        ref_fixed, ref_decision, achievable = _enumerate(c, q, y, t)
        result = curves(c, q, y, t)
        self.assertEqual(set(result), {"fixed", "decision", "mixed"})
        self.assertEqual(result["fixed"], ref_fixed)
        self.assertEqual(result["decision"], [(*v, "decision") for v in ref_decision])
        self.assertEqual([p[:3] for p in result["mixed"]],
                         _sky(v for vectors in achievable.values() for v in vectors))
        for f, p, z, w in result["mixed"]:
            prefix, value = w.split(":", 1)
            self.assertEqual(prefix, "threshold")
            cut = float.fromhex(value)
            self.assertIn(cut, achievable)
            self.assertIn((f, p, z), achievable[cut])
        for points in result.values():
            for row in points:
                self.assertTrue(all(type(v) is int for v in row[:3]))
        return result

    def test_exhaustive_binary_tables(self):
        for scores in product((0.0, 1.0), repeat=10):
            matrix = np.asarray(scores).reshape(5, 2)
            self.check_exact(matrix[:2], matrix[2:], [0, 1, 1], [0, 1, 0])

    def test_integer_rank_and_repeated_values(self):
        # Actual rank drops from maximum at n=20 and again at n=40.
        q = [[0, 2, 1], [3, 4, 2], [-1, 1, 1], [2, 3, 0]]
        for n in (19, 20, 21, 39, 40, 41):
            cal = [[-3] * 3] * (n - 4) + [[0, 1, 4], [0, 2, 4],
                                              [1, 2, 3], [3, 3, 0]]
            self.check_exact(cal, q, [0, 1, 1, 0], [0, 0, 1, 0])

    def test_only_interior_threshold_is_optimal(self):
        r = self.check_exact([[0, 1, 2]], [[1] * 3, [2] * 3], [0, 1], [0, 1])
        self.assertEqual(r["mixed"], [(0, 1, 1, "threshold:" + float(1).hex())])

    def test_no_interpolation_or_tolerance(self):
        above = np.nextafter(1.0, np.inf)
        r = self.check_exact([[1, 1]], [[1, 1], [above, above]], [0, 1], [0, 1])
        self.assertEqual([p[:3] for p in r["fixed"]], [(0, 1, 1)] * 2)
        # No observed calibration score lies between the two query scores.
        r = self.check_exact([[0, 3]], [[1, 1], [2, 2]], [0, 1], [0, 1])
        self.assertEqual([p[:3] for p in r["mixed"]], [(0, 0, 0), (1, 1, 1)])

    def test_unordered_bounds(self):
        # Constant arm shift alone makes the mixed oracle perfect.
        r = self.check_exact([[0, 100]], [[0, 100]] * 2, [0, 1], [0, 1])
        self.assertEqual(r["decision"][0][:3], (0, 0, 0))
        self.assertEqual(r["mixed"][0][:3], (0, 1, 1))
        # Conversely, independent thresholds allow a point no common cut allows.
        r = self.check_exact([[0, 100]], [[50, 99], [1, 0]], [0, 1], [0, 1])
        self.assertEqual(r["decision"][0][:3], (0, 1, 1))
        self.assertEqual([p[:3] for p in r["mixed"]], [(0, 0, 0), (1, 1, 1)])

    def test_missing_class_and_one_action(self):
        self.check_exact([[2]], [], [], [])
        self.check_exact([[2], [1]], [[0], [3]], [1, 1], [1, 0])
        self.check_exact([[1, 2]], [[3, 3], [2, 2]], [0, 0], [0, 0])
        self.check_exact([[1, 2]], [[3, 3], [2, 2]], [1, 1], [0, 0])

    def test_bad_inputs(self):
        c, q = np.zeros((3, 2)), np.ones((1, 2))
        for a, b in ((c[:0], q), (c[:, :0], q[:, :0]), (c, q[:, :1]),
                     (c.ravel(), q), (c, q.ravel()), (c.astype("f"), q),
                     (c, q * np.inf), (np.full_like(c, np.nan), q)):
            with self.assertRaises(ValueError):
                curves(a, b, [True], [False])
        for y, z in (([1], [False]), ([True], [1]), ([False], [True]),
                     ([True], []), ([[True]], [False])):
            with self.assertRaises(ValueError):
                curves(c, q, y, z)


class TestCombine(unittest.TestCase):
    def check_exact(self, products, cap):
        keys = sorted(products)
        possible = {}
        for path in product(*(products[key] for key in keys)):
            counts = tuple(sum(row[i] for row in path) for i in range(3))
            if cap is None or counts[0] <= cap:
                possible[tuple(row[3] for row in path)] = counts
        result = combine(products, cap)
        self.assertEqual([row[:3] for row in result], _sky(possible.values()))
        for f, p, t, choices in result:
            self.assertEqual(list(choices), keys)
            self.assertEqual(possible[tuple(choices.values())], (f, p, t))
        self.assertEqual(result, combine(dict(reversed(list(products.items()))), cap))

    def test_enumerate_product_paths(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            tables = {}
            for name in ("p4", "p1", "p3", "p2"):
                tables[name] = [(f, p, rng.integers(p + 1), f"arm:{i}")
                                for i, (f, p) in enumerate(rng.integers(8, size=(4, 2)))]
            for cap in (None, 0, 7, 13):
                self.check_exact(tables, cap)

    def test_distinct_tradeoffs_and_witnesses(self):
        rows = [(0, 3, 2, "a"), (0, 4, 1, "b"), (0, 3, 2, "duplicate"),
                (0, 3, 1, "weak"), (1, 4, 2, "c"), (2, 4, 1, "bad")]
        self.assertEqual(combine({"p": rows}, None), [
            (0, 4, 1, {"p": "b"}), (0, 3, 2, {"p": "a"}), (1, 4, 2, {"p": "c"})])
        self.check_exact({"p": rows, "r": rows}, 1)
        self.check_exact({"p": rows, "r": rows}, None)

    def test_large_integer_and_empty_cases(self):
        n = 2**60
        self.check_exact({"p": [(0, n, n, "x"), (0, n + 1, n - 1, "y")]}, None)
        self.check_exact({}, 0)
        self.check_exact({"p": []}, None)
        self.check_exact({"p": [(1, 0, 0, "x")]}, 0)

    def test_invalid(self):
        for cap in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                combine({}, cap)
        for row in ((-1, 0, 0, "a"), (1, 0, 1, "a"), (0, 1.0, 0, "a"),
                    (0, 1, 1, ""), (0, 2, 1, 0)):
            with self.assertRaises(ValueError):
                combine({"p": [row]}, None)


if __name__ == "__main__":
    unittest.main()
