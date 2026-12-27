import unittest
import itertools
import numpy as np
from dose.rise_score import quota
from dose.rise import geometry
from dose.two import template, render
from contrast.score import P


class Rise(unittest.TestCase):
    def test_quota(self):
        v = np.array([-1, 0, 1, 1, 1, -1, 0])
        w = np.array([True, False, True, False, True, False, True])
        cond = np.array([0, 0, 0, 1, 1, 1, 1])
        vals = [
            v[list(a + b)].sum()
            for a in itertools.combinations(range(3), 2)
            for b in itertools.combinations(range(3, 7), 2)
        ]
        ev, tail = quota(v, w, cond)
        self.assertAlmostEqual(ev, np.mean(vals))
        self.assertAlmostEqual(tail, (np.array(vals) >= v[w].sum()).mean())

    def test_geometry(self):
        c, edge, frac = geometry(np.array([0, 1]), np.array([51, 52]))
        np.testing.assert_array_equal(frac, [0, 1])
        self.assertAlmostEqual(edge[0], 0.3)
        self.assertEqual(edge[1], 0)
        self.assertGreater(c.min(), 0)

    def test_render(self):
        base = np.random.default_rng(31).integers(256, size=(1024 * 1024, 3), dtype=np.uint8)
        for k in (0, 1):
            pix, sign, record = template(P[0], 13, k, base)
            self.assertGreaterEqual(record["separation"], 256)

            def run(area, a, b):
                image, energy = render(base, pix, sign, area, a, b)
                diff = np.asarray(image).reshape(-1, 3).astype(int) - base
                self.assertEqual(energy, np.sum(diff**2))
                return diff

            diff = run(320, 112, 64)
            np.testing.assert_array_equal(diff, run(320, 112, 0) + run(320, 0, 64))
            self.assertEqual(np.sum(abs(run(640, 112, 0))), np.sum(abs(run(320, 112, 112))))
