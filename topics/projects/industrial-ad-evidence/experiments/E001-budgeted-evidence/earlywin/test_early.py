"""CPU checks of packed order, shape-matched budgets and native masks."""

import unittest
import numpy as np
import torch

from earlywin.core import Windows, grid_labels, SIZES


class Tests(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(len(SIZES), 16)
        self.assertEqual(sum(SIZES), 784)
        np.testing.assert_array_equal(np.bincount(grid_labels()) * 4, SIZES)

    def test_selection(self):
        w = Windows(torch.device("cpu"))
        for name, n in (("quarter", 256), ("half", 384), ("inner", 384), ("large", 512), ("all", 784)):
            for choice in (w.center, w.center * 0, torch.arange(16)):
                take = w.pick(choice, name)
                self.assertEqual(len(take), n)
                self.assertEqual(take.unique().numel(), n)
                labels = w.labels[take]
                m = labels[None, :] == labels[:, None]
                self.assertTrue(torch.equal(w.plans[name][0], m))
                counts = torch.bincount(labels, minlength=16)
                self.assertTrue(((counts == 0) | (counts == w.lengths)).all())

    def test_paired_ties(self):
        from earlywin.score import paired_roc

        neg = np.arange(30) < 20
        scores = dict(z=np.ones(30), perfect=(~neg).astype(float))
        boot = paired_roc(scores, neg, ~neg, 1, 25)
        np.testing.assert_allclose(boot["z"], 0.05)
        np.testing.assert_array_equal(boot["perfect"], 1.0)

    def test_readout(self):
        from earlywin.score import score_all, top2

        x = np.arange(17)[:, None] + np.array([1.0, 2.0, 2.0, 0.0])
        z = score_all({("a", 16): x, ("a", 23): x * 2 + 5})
        np.testing.assert_array_equal(top2(x)[0], [1, 2])
        r = z["a.16"]
        np.testing.assert_array_equal(r, np.arange(17) + 2.0)
        np.testing.assert_allclose(z["a.fusion"], (r - r[:16].mean()) / r[:16].std())

    def test_bit_match(self):
        from earlywin.exact import exact

        w = Windows(torch.device("cpu"))
        x = torch.zeros(784, 4, dtype=torch.float16)
        keys = torch.stack([x.clone(), x.clone()])
        keys[1, 783, 0] = -0.0
        self.assertTrue((x == keys[1]).all())
        hit = exact(keys, x, w)
        self.assertEqual(int(hit.sum()), 31)
        self.assertFalse(hit[1, -1])

    def test_rgb(self):
        from types import SimpleNamespace
        from PIL import Image
        from earlywin.exact import rgb
        from earlywin.pixels import pixels

        a = np.random.default_rng(11).integers(0, 256, size=(392, 392, 3), dtype=np.uint8)
        order = torch.tensor(np.argsort(grid_labels(), kind="stable"))
        layout = SimpleNamespace(rgb=torch.tensor(a), order=order)
        flat = rgb(layout).numpy()
        ix = 0
        for n, x in zip(SIZES, pixels(Image.fromarray(a)), strict=True):
            np.testing.assert_array_equal(flat[ix : ix + n].reshape(-1, 3), x)
            ix += n

    def test_ring(self):
        from earlywin.swap import shifts

        rows = [dict(id=str(i), role="trainfit" if i < 16 else "dev") for i in range(53)]
        for k in (1, 5, 11):
            ix = shifts(rows, k)
            self.assertTrue((ix != np.arange(len(ix))).all())
            np.testing.assert_array_equal(np.sort(ix[:16]), np.arange(16))
            np.testing.assert_array_equal(np.sort(ix[16:]), np.arange(16, 53))

    def test_route_marginal(self):
        from earlywin.swap import variants

        rows = [dict(id=str(i), role="trainfit" if i < 16 else "dev") for i in range(53)]
        x = np.random.default_rng(82).normal(size=(53, 16))
        mask = x > 0.3
        data = variants(rows, x, mask)
        for method in ("shift1", "shift5", "shift11"):
            np.testing.assert_allclose(data[method][:16].sum(0), x[:16].sum(0))
            np.testing.assert_allclose(data[method][16:].sum(0), x[16:].sum(0))
        y = x.copy()
        y[16:] = 0
        changed = variants(rows, y, y > 0.3)
        for arm in ("average", "frequency"):
            np.testing.assert_array_equal(data[arm], changed[arm])

    def test_budget_maps(self):
        from earlywin.width import validate, FILL

        x = np.ones((3, 7, 7, 196), np.float32)
        for a, n in enumerate((64, 96, 128, 64, 96, 128, 196)):
            x[:, a, :, n:] = FILL
        validate(x)
        x[:, 0, :, [1, 133]] = x[:, 0, :, [133, 1]]
        with self.assertRaises(AssertionError):
            validate(x)

    def test_subsets(self):
        import itertools
        from earlywin.opportunity import opportunity, combinations

        p = np.array([[0.1, 0.8], [0.2, 1.0]])
        n = np.array([[0.1, 0.2], [0.2, 0.4], [0.2, 0.3], [1.0, 0.2]])
        checks = []
        for x, y in itertools.combinations(n, 2):
            for i, j in itertools.product(x, y):
                checks.append(p > max(i, j))
        np.testing.assert_allclose(opportunity(p, n, m=2), np.mean(checks, axis=0))
        self.assertEqual(len(combinations(384, 512)[0]), 15)
        self.assertEqual(len(combinations(256, 384)[0]), 24)
        self.assertEqual(len(combinations(512, 784)[0]), 1260)

    def test_opportunity_raster(self):
        from earlywin.opportunity import candidates

        x = np.ones((2, 196), dtype=np.float32)
        score, ix = candidates(x, 512, 784)
        self.assertTrue((score == 1).all())
        self.assertTrue((ix[:, :, 0] < ix[:, :, 1]).all())
        self.assertEqual(score.shape, (2, 1260))

    def test_factor_efficiency(self):
        from earlywin.factors import coefficients

        m = coefficients(6)
        votes = np.array([bool(i & 7) for i in range(64)])
        np.testing.assert_allclose(m @ votes, [1 / 3, 1 / 3, 1 / 3, 0, 0, 0], atol=1.0e-10)

    def test_order_average(self):
        from earlywin.stage_space import STEPS, order_matrix

        a = order_matrix()
        x = np.array([sum(j * j for j in v) for v in STEPS])
        np.testing.assert_allclose(a @ x, [1, 3, 1, 3, 1, 3])

    def test_shared_thresholds(self):
        from earlywin.reversal import gains
        from scale.score import alerts

        rng = np.random.default_rng(238)
        a, b = rng.integers(0, 12, size=(2, 15))
        p, q = rng.integers(3, 14, size=(2, 25))
        cuts = np.unique(a)
        allowed = a[None, :] <= cuts[:, None]
        probs = np.diff(alerts(allowed, 14), prepend=0.0)
        w = gains(allowed, probs, q, b, p[:, None] > cuts)
        direct = np.zeros_like(w)
        for j in range(15):
            t = np.delete(a, j).max()
            u = np.delete(b, j).max()
            direct[:, np.searchsorted(cuts, t)] += ((p > t) & (q <= u)) / 15
        np.testing.assert_allclose(w, direct, atol=1e-12)

    def test_restore(self):
        w = Windows(torch.device("cpu"))
        cache = torch.arange(8 * 784).view(8, 784, 1)
        donor = torch.arange(16) % 8
        sel = w.pick(w.center, "half")
        y = w.scatter(cache, donor, sel, torch.full((384, 1), -1, dtype=torch.long))
        mask = torch.ones(784, dtype=torch.bool)
        mask[sel] = False
        self.assertTrue((y[~mask] == -1).all())
        self.assertTrue((y[mask, 0] == donor[w.labels[mask]] * 784 + w.all[mask]).all())


if __name__ == "__main__":
    unittest.main()
