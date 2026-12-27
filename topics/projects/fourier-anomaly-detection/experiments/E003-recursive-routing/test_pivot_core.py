"""Synthetic CPU checks for R73. Build pivot_core.py --build first."""
from itertools import product
import json
import unittest

import numpy as np

import pivot_core as pc


def unit(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def qr_oracle(x, a, k, weight):
    """Rebuild a basis directly in the original feature space at every step."""
    weights = a if weight == "a" else np.ones(len(a))
    order = [int(np.argmax(a))]
    gain = [1.]
    min_margin = np.inf
    while len(order) < k:
        orthogonal, _ = np.linalg.qr(x[order].T, mode="reduced")
        outside = x-(x @ orthogonal) @ orthogonal.T
        raw = np.sum(outside*outside, axis=1)
        values = weights*raw
        values[order] = -np.inf
        winner = int(np.argmax(values))
        min_margin = min(min_margin, values[winner]-np.sort(values)[-2])
        gain.append(raw[winner])
        order.append(winner)
    return order, gain, min_margin


class Pivot(unittest.TestCase):
    def check(self, a, g, k, mode, weight):
        order, stats = pc.select(a, g, k, mode, weight=weight)
        want, audit = pc.reference(a, g, k, mode, weight=weight)
        np.testing.assert_array_equal(order, want)
        self.assertEqual(stats, audit)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(order.dtype, np.int64)
        self.assertEqual(len(set(order)), k)
        self.assertEqual(order[0], np.argmax(a))
        self.assertEqual(stats["active"][0], len(a))
        self.assertEqual(stats["novelty"][0], 1.)
        self.assertEqual(stats["score"][0], 1. if weight == "one" else a.max())
        self.assertEqual(stats["steps"], min(2, k) if mode == "frozen" else k)
        self.assertEqual(stats["rank"], k-stats["fallback_steps"] if mode == "span" else None)
        self.assertTrue(np.all(np.diff(stats["active"]) <= 0))
        self.assertTrue(np.all(np.diff(stats["score"]) <= 0))
        self.assertTrue(np.all(np.asarray(stats["final_novelty"])[order] == 0))
        return order, stats

    def test_random_full_prefix(self):
        rng = np.random.default_rng(73)
        for n, d in ((1, 3), (7, 11), (19, 7), (33, 46)):
            x = unit(rng.normal(size=(n, d)))
            gram = (x @ x.T).astype(np.float32)
            a = rng.random(n, dtype=np.float32)
            for weight in pc.WEIGHTS:
                starts = []
                for mode in pc.MODES:
                    one, first = self.check(a, gram, 1, mode, weight)
                    order, _ = self.check(a, gram, n, mode, weight)
                    self.assertEqual(order[0], one[0])
                    self.assertIsNone(first["first_fallback"])
                    starts.append(order[:2].tolist())
                self.assertEqual(starts, [starts[0]]*3)

    def test_image_size(self):
        rng = np.random.default_rng(973)
        x = unit(rng.normal(size=(576, 288)))
        g = (x @ x.T).astype(np.float32)
        a = rng.random(576, dtype=np.float32)
        for mode, weight in product(pc.MODES, pc.WEIGHTS):
            order, stats = self.check(a, g, 192, mode, weight)
            prefix, check = pc.select(a, g, 72, mode, weight=weight)
            np.testing.assert_array_equal(prefix, order[:72])
            self.assertEqual(check["novelty"], stats["novelty"][:72])

    def test_qr_in_original_space(self):
        rng = np.random.default_rng(173)
        for weight in pc.WEIGHTS:
            verified = 0
            for _ in range(24):
                x = unit(rng.normal(size=(13, 21)))
                a = rng.uniform(.2, 1., size=len(x)).astype(np.float32)
                want, gains, gap = qr_oracle(x, a, 10, weight)
                # QR on FP64 vectors and a rounded Gram can order near ties differently.
                if gap < 1.e-4:
                    continue
                order, info = pc.select(a, (x@x.T).astype(np.float32), 10, "span", weight=weight)
                self.assertEqual(order.tolist(), want)
                np.testing.assert_allclose(info["novelty"], gains, atol=3.e-6, rtol=0.)
                verified += 1
            self.assertGreater(verified, 0)

    def test_three_distinct_third_steps(self):
        # Row 2 lies in span(0,1), row 3 projects mostly on 1, row 4 is perpendicular.
        x = unit(np.array([[1.,0,0,0], [0,1.,0,0], [1.,1.,0,0], [0,.8,.6,0], [0,0,0,1.]]))
        gram = (x@x.T).astype(np.float32)
        a = np.array([2., 1., .99, .9, .4], np.float32)
        for mode, third in (("span", 4), ("line", 2), ("frozen", 3)):
            order, _ = self.check(a, gram, 3, mode, "a")
            self.assertEqual(order.tolist(), [0, 1, third])

    def test_sign_and_diagonal(self):
        a = np.array([1., 2., 2., .1], np.float32)
        x = np.array([[0,1.,0], [2.,0,0], [-3.,0,0], [0,0,.5]])
        g = (x@x.T).astype(np.float32)
        g[0, 1] = 1.e-5
        g[1, 0] = -1.e-5
        for mode in pc.MODES:
            order, info = self.check(a, g.T, 4, mode, "one")
            self.assertEqual(order.tolist(), [1, 0, 3, 2])
            self.assertEqual(info["novelty"], [1., 1., 1., 0.])
            self.assertEqual(info["active"], [4, 2, 1, 0])
            self.assertEqual(info["first_fallback"], 4)
            self.assertEqual(info["fallback_reason"], "rank" if mode == "span" else "coverage")

    def test_near_duplicate_and_roundoff(self):
        a = np.ones(5, np.float32)
        x = unit(np.array([[1.,0,0,0], [0,1.,0,0], [-1.,0,0,0], [1.,0,.001,0], [1.,0,0,.01]]))
        gram = (x@x.T).astype(np.float32)
        order, s = self.check(a, gram, 5, "span", "one")
        self.assertEqual(order.tolist(), [0, 1, 4, 2, 3])
        self.assertEqual(s["rank"], 3)
        self.assertEqual(s["first_fallback"], 4)
        g = np.ones((3, 3), np.float32)
        g[1, 0] = g[0, 1] = np.nextafter(np.float32(1), np.float32(2))
        for mode in pc.MODES:
            _, s = self.check(a[:3], g, 3, mode, "a")
            self.assertLess(s["min_raw"], 0.)
            self.assertGreaterEqual(s["min_raw"], -pc.TAU)
            self.assertEqual(s["fallback_steps"], 2)

    def test_zero_weight_and_terminal_state(self):
        g = np.eye(5, dtype=np.float32)
        for mode in pc.MODES:
            for nonzero in (False, True):
                a = np.zeros(5, np.float32)
                if nonzero:
                    a[2] = 2.
                order, s = self.check(a, g, 3, mode, "a")
                self.assertEqual(order.tolist(), [2, 0, 1] if nonzero else [0, 1, 2])
                self.assertEqual(s["active"], [5, 4, 3])
                self.assertEqual(s["first_fallback"], 2)
                self.assertEqual(s["fallback_reason"], "weight")
                self.assertEqual(s["zero_score_steps"], 2 if nonzero else 3)
                self.assertEqual(s["final_novelty"], [0., 0., 0., 1., 1.])
        x = unit(np.array([[1.,0.], [0.,1.], [.6,.8]]))
        g = (x@x.T).astype(np.float32)
        a = np.array([1.,1.,.5], np.float32)
        for mode, last in (("span", 0.), ("line", .36), ("frozen", .64)):
            _, s = self.check(a, g, 2, mode, "a")
            self.assertAlmostEqual(s["final_novelty"][2], last, places=6)

    def test_indefinite_and_malformed(self):
        a = np.array([1., .8, .5], np.float32)
        g = np.eye(3, dtype=np.float32)
        for solver in (pc.select, pc.reference):
            for z in (.9, 1.):
                bad = np.array([[1., z, z], [z, 1., -z], [z, -z, 1.]], np.float32)
                with self.assertRaises(ValueError):
                    solver(a, bad, 3, "span")
            for x, y in ((a, g*0), (a-1, g), (a, g[:2]), (a, g.astype(float)),
                         (a.astype(float), g), (a, np.full_like(g, np.inf)),
                         (np.full_like(a, np.nan), g), (a, np.array([[1,1.01,0],[1.01,1,0],[0,0,1]], np.float32))):
                with self.assertRaises(ValueError):
                    solver(x, y, 2, "line")
            for k in (0, 4, True):
                with self.assertRaises(ValueError):
                    solver(a, g, k, "line")
            with self.assertRaises(ValueError):
                solver(a, g, 2, "unknown")
            with self.assertRaises(ValueError):
                solver(a, g, 2, "span", weight="other")


if __name__ == "__main__":
    unittest.main()
