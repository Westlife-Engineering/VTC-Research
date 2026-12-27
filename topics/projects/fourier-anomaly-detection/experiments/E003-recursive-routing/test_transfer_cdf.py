"""Synthetic exact checks of D85 strict staircases and alarm comparisons."""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import math
import unittest

from transfer_cdf import Transfer, counts, direct


def brute_curve(a, b, x):
    # Evaluate every attainable strict threshold directly, without counting
    # jumps, using the most extreme rational thresholds for both ends.
    values = list(a)+list(b)
    thresholds = [min(values)-1, *values, max(values)+1]
    points = [(F(sum(u < t for u in a), len(a)), F(sum(v < t for v in b), len(b)))
              for t in thresholds]
    same = [q for p, q in points if p == x]
    if same:
        return min(same), max(same)
    return max(q for p, q in points if p < x), min(q for p, q in points if p > x)


def order_alarm(a, h, s):
    values = sorted(list(a)+list(h))
    return s > values[math.ceil(F(19*len(values), 20))-1]


class TransferCurve(unittest.TestCase):
    def test_exhaustive_small_ties(self):
        for n in (1, 2, 3):
            samples = list(combinations_with_replacement((-1, 0, 1), n))
            for a, b in product(samples, repeat=2):
                t = Transfer([(a, b)])
                for x in {F(k, d) for d in (n, 5) for k in range(d+1)}:
                    self.assertEqual(t.bounds(x), brute_curve(a, b, x), (a, b, x))

    def test_vertical_segments_and_gaps(self):
        t = Transfer({"p": ([0, 0, 4, 4], [-1, 0, 1, 6])})
        checks = [(0, (0, F(1, 4))), (F(1, 4), (F(1, 4), F(1, 2))),
                  (F(1, 2), (F(1, 2), F(3, 4))), (F(3, 4), (F(3, 4), F(3, 4))),
                  (1, (F(3, 4), 1))]
        for x, bounds in checks:
            self.assertEqual(t.bounds(x), bounds)
        # The tied jump has no intermediate threshold even on an identity map.
        t = Transfer([([0, 0], [0, 0])])
        self.assertEqual(t.bounds(0), (0, 0))
        self.assertEqual(t.bounds(1), (1, 1))
        self.assertEqual(t.bounds(F(1, 2)), (0, 1))

    def test_exact_abscissa(self):
        t = Transfer([([0, 3, 3], [1, 2, 3])])
        x = F(1, 3)
        self.assertEqual(t.bounds(x), (0, F(2, 3)))
        self.assertEqual(t.bounds(x-F(1, 10**30)), (0, 0))
        self.assertEqual(t.bounds(x+F(1, 10**30)), (F(2, 3), 1))
        self.assertEqual(t.predict([0, 0, 1, 1, 1, 1], [], 1)["x"], x)
        with self.assertRaises(ValueError):
            t.bounds(1/3)

    def test_product_weight_and_reuse(self):
        source = [([0], [2]), ([3, 3, 3], [0, 0, 0])]
        t = Transfer(source)
        self.assertEqual(t.shift, F(-1, 2))
        self.assertEqual(t.bounds(1), (F(1, 2), 1))
        for x in (F(0), F(2, 7), F(1)):
            values = [brute_curve(a, b, x) for a, b in source]
            self.assertEqual(t.bounds(x), tuple(sum(r)/2 for r in zip(*values)))
        target = t.predict([0]*19, [-1], 1)
        self.assertEqual(target, dict(x=1, lo=F(1, 2), hi=1, lower=F(21, 2), upper=20,
                                      left_l=19, left_h=1, cut=19, status="unknown"))
        for k in ("x", "lo", "hi", "lower", "upper"):
            self.assertIsInstance(target[k], F)
        source[0][0][0] = 999
        self.assertEqual(t.predict([0]*19, [-1], 1), target)
        self.assertEqual(t.shift, F(-1, 2))

    def test_integer_line_and_partial_counts(self):
        # 18 H below, 2 L, cut = 19. Rounding 18.75 to 19 would flip this.
        a, h, s = [0, 2], [-1]*18, 1
        t = Transfer([([0]*4+[2]*4, [0]*3+[2]*5)])
        row = t.predict(a, h, s)
        self.assertEqual((row["lower"], row["upper"], row["status"]), (F(75, 4), F(75, 4), "low"))
        t = Transfer([([0, 2], [0, 2])])
        row = t.predict(a, h, s)
        self.assertEqual((row["lower"], row["upper"], row["status"]), (19, 19, "high"))
        t = Transfer([([0, 2], [1, 2])])
        row = t.predict(a, h, s)
        self.assertEqual((row["lower"], row["upper"], row["status"]), (18, 19, "unknown"))

    def test_direct_and_shift(self):
        for n in (1, 2, 18, 19, 20, 21, 39, 40, 41, 100):
            a = [k % 5 for k in range(n//2)]
            h = [k % 3 for k in range(n-len(a))]
            for s in (-2, 0, 1, 2, 3, 4, 5):
                self.assertEqual(direct(a, h, s), order_alarm(a, h, s))
                self.assertEqual(counts(a, h, s)[2], math.ceil(F(19*n, 20)))
        self.assertTrue(direct([0], [0]*18+[1], 1))
        self.assertFalse(direct([1], [0]*18+[1], 1))
        t = Transfer([([0, 0, 0], [1, 0, 0])])
        self.assertFalse(t.shift_alarm([0], [], F(1, 3)))
        self.assertTrue(t.shift_alarm([0], [], F(1, 3)+F(1, 10**30)))
        for s in (F(-1), F(1, 3), F(5, 3), F(2), F(7, 3)):
            a = [0, 1, 2, 3, 4]*4
            h = [2, 2, 2, 3]
            self.assertEqual(t.shift_alarm(a, h, s), order_alarm([v+F(1, 3) for v in a], h, s))
        # An intervened L shift must not shift the fixed H side.
        down = Transfer([([1], [0])])
        self.assertFalse(down.shift_alarm([0], [0], 0))
        self.assertTrue(down.shift_alarm([0], [-1], 0))

    def test_binary_float_ties_and_empty_sides(self):
        t = Transfer([([0.1], [0.3])])
        self.assertEqual(t.shift, F(0.3)-F(0.1))
        self.assertFalse(t.shift_alarm([0.1], [], 0.3))
        self.assertTrue(t.shift_alarm([0.1], [], math.nextafter(0.3, math.inf)))
        self.assertFalse(direct([], [1.0], 1.0))
        self.assertTrue(direct([0.0], [], 1.0))
        self.assertTrue(t.shift_alarm([], [0.0], 1.0))
        with self.assertRaises(ValueError):
            t.predict([], [0.0], 1.0)
        for f in (direct, t.shift_alarm, t.predict):
            with self.assertRaises(ValueError):
                f([], [], 1.0)

    def test_bad_input(self):
        for sources in ([], {}, [([], [])], [([0], [])], [([0], [0, 1])], [(None, [1])]):
            with self.assertRaises(ValueError):
                Transfer(sources)
        t = Transfer([([0], [1])])
        for x in (-1, 2, F(11, 10), False, float("nan")):
            with self.assertRaises(ValueError):
                t.bounds(x)
        for bad in (float("inf"), -float("inf"), float("nan"), None, True, "1"):
            with self.assertRaises(ValueError):
                Transfer([([0], [bad])])
            for f in (direct, t.predict, t.shift_alarm):
                for args in (([0], [bad], 0), ([bad], [], 0), ([0], [], bad)):
                    with self.assertRaises(ValueError):
                        f(*args)


if __name__ == "__main__":
    unittest.main()
