"""CPU invariants; no manifests or pretrained models required."""

import unittest
import numpy as np
from PIL import Image

from susceptibility.design import edit, center, sites, ALL, GROUPS
from susceptibility.outcomes import area_weights, scores, NAMES
from susceptibility.learning import ridge, predict, margin
from susceptibility.allocate import half
from susceptibility.blind import objective, dynamic, exact_object_null


class Tests(unittest.TestCase):
    def test_energy(self):
        a = np.random.default_rng(24071).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        for label in GROUPS:
            changes, m = edit(Image.fromarray(a), 0, 5, label)
            y, x = m["cy"], m["cx"]
            box = np.s_[y - 24 : y + 25, x - 24 : x + 25, :]
            diffs = [np.asarray(im)[box].astype(int) - a[box] for im in changes]
            u, v = [sorted(map(tuple, diff.reshape(-1, 3))) for diff in diffs]
            self.assertEqual(u, v)
            self.assertEqual(m["l1"], abs(diffs[0]).sum())
            self.assertGreater(m["support"][0], m["support"][1])

    def test_positions(self):
        self.assertEqual(sum(len(list(sites(p, i))) for p in ALL for i in range(16)), 1920)
        base = {center(i, "seen") for i in range(8)}
        new = {center(i, "new") for i in range(8)}
        self.assertFalse(base & new)
        for i in range(8):
            self.assertEqual(center(i, "seen"), center(i, "arc"))
            self.assertEqual(tuple(np.subtract(center(i, "shift"), center(i, "seen"))), (11, -11))

    def test_area(self):
        for g in (14, 24):
            for label in GROUPS:
                point = center(0, label)
                area, mask = area_weights(point, g)
                self.assertAlmostEqual(sum(area), 144**2)
                self.assertTrue(np.all(area[mask] > 0))
                z = scores(np.ones((3, 3, g * g)), point, g)
                np.testing.assert_allclose(z, np.ones((3, len(NAMES))))

    def test_ranking(self):
        np.testing.assert_array_equal(half(np.ones((3, 8))), np.full((3, 8), 0.5))
        w = half(np.array([[1, 1, 2, 1, 1, 1, 1, 1]]))
        self.assertEqual(w[0, 2], 1)
        self.assertAlmostEqual(w.sum(), 4)

    def test_fit(self):
        gen = np.random.default_rng(24071)
        x = gen.normal(size=(14, 8, 15))
        y = x[:, :, 5] + 2 * x[:, :, 3]
        k = np.arange(len(x))
        a = ridge(x, y, k < 10, (k >= 10) & (k < 12))
        y[12:] *= 10
        self.assertEqual(a, ridge(x, y, k < 10, (k >= 10) & (k < 12)))
        self.assertAlmostEqual(predict(x, a).sum(), 0.0)

    def test_placement(self):
        from susceptibility.repeat import translate, moved

        pixels = np.random.default_rng(42).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        im = Image.fromarray(pixels)
        for shift in (-1, 1):
            v = np.asarray(translate(im, shift))
            for j in range(8):
                y, x = center(j, "seen")
                a, b = moved(j, shift)
                np.testing.assert_array_equal(
                    v[a - 72 : a + 72, b - 72 : b + 72], pixels[y - 72 : y + 72, x - 72 : x + 72]
                )

    def test_conditioning(self):
        from itertools import combinations
        from susceptibility.saturation import conditional

        # Hand enumeration, without assumptions about the order of the input.
        rows = [("a", 0, 0, 1, 1), ("a", 0, 0, 1, 0), ("a", 0, 1, 0, 0), ("a", 0, 1, 0, 1)]
        agg = conditional(rows, 0)
        population = [sum(rows[i][-1] - rows[i][2] for i in v) for v in combinations(range(4), 2)]
        self.assertAlmostEqual(agg["expected"], np.mean(population))
        self.assertAlmostEqual(agg["sd"], np.std(population))
        self.assertAlmostEqual(agg["p_upper"], 1 / 3)
        exact = conditional(rows, 3)
        self.assertEqual(exact["sd"], 0.0)
        self.assertEqual(exact["residual"], 0.0)

    def test_decomposition(self):
        from susceptibility.real_score import summarize
        from susceptibility.allocate import bootstrap

        rng = np.random.default_rng(24071)
        n = 24
        products = np.repeat(["z", "a", "b"], [5, 10, 9])
        mask = np.zeros((n, 2, 8))
        mask[np.arange(n), np.arange(n) % 2, np.arange(n) % 8] = 1
        d = rng.normal(size=mask.shape)
        w = half(rng.normal(size=d.shape))
        result = summarize(d, mask, w, bootstrap(products), products)
        self.assertAlmostEqual(result["gain"], (mask * d * (w - 0.5)).sum() / n)
        self.assertAlmostEqual(result["cov"] + result["coverage"], result["gain"])

    def test_null(self):
        gen = np.random.default_rng(24071)
        lo, hi = gen.normal(size=(2, 4, 8, 3))
        j, w = exact_object_null(lo, hi)
        self.assertEqual(len(w), 6)
        self.assertAlmostEqual(j.mean(), 0.0)
        t = half((margin(hi) - margin(lo)).mean(1))[:, None]
        self.assertAlmostEqual(objective(lo, hi, t)["gain"], j.max())
        risks = gen.normal(size=(4, 8, 3, 8))
        for item in dynamic(risks, lo, lo).values():
            self.assertAlmostEqual(item["gain"], 0.0)
            self.assertEqual(item["gain_win"], 0.0)


if __name__ == "__main__":
    unittest.main()
