"""Synthetic checks only. No workpiece, feature or mask files."""

import unittest
import numpy as np
import torch
from spatialzoom.regions import overlap, keep, proposals, specs, donor, auxiliary
from spatialzoom.service import Selector, Zoom
from peakspace.peaks import select


class Checks(unittest.TestCase):
    def test_areas(self):
        w = overlap()
        np.testing.assert_allclose(w.sum(0), 28 / 20)
        np.testing.assert_allclose(w.sum(1), 1)
        a = np.random.default_rng(1).normal(size=(20, 20))
        self.assertAlmostEqual((w @ a @ w.T).mean(), a.mean())

    def test_readout(self):
        # Simulated cosine distances with ties and close peaks across a grid boundary.
        prog = object.__new__(Zoom)
        k = torch.arange(3136)
        prog.y, prog.x = k // 56, k % 56
        prog.cell_order = Selector("mix392", "cpu").groups.flatten()
        ix = torch.tensor([1, 2, 3, 4, 5, 62, 88, 104])
        feat = torch.eye(384, dtype=torch.float32)[: len(ix)]
        bank = torch.zeros(1, 384)
        bank[0, : len(ix)] = torch.tensor([0.0, 0.0, 0.125, 0.125, 0.25, 0.25, 0.25, 0.5])
        bank[0, -1] = (1.0 - bank.square().sum()).sqrt()
        d = np.full((1, 3136), -np.inf)
        d[0, ix] = 1 - bank[0, : len(ix)].numpy()
        for method in ("g2", "far32"):
            gold = select(d, 56, method)
            score, pair = prog.read(feat, ix, bank, method)
            np.testing.assert_array_equal(pair, gold.positions[0])
            self.assertEqual(float(score), gold.score[0])

    def test_allocation(self):
        from spatialzoom.cross import order, policies, slot, REAL
        from spatialzoom.attribute import allocation

        objects = [dict(id=str(i), role="dev") for i in range(6)]
        heat = np.random.default_rng(911).uniform(size=(6, 400)).astype(np.float32)
        pri = policies(heat, objects)
        for key in REAL:
            positions = slot(pri, key)
            for mode, ix in allocation(heat, positions):
                for t, j in enumerate(ix):
                    self.assertEqual(len(np.unique(j)), 1372 if mode == "extra" else 784)
                    self.assertTrue(np.isin(j, positions[t]).all())
                    if mode == "one":
                        self.assertEqual(len(np.unique(j // 112 * 28 + j % 56 // 2)), 784)
        for r in objects:
            ix = order("shared", r)
            np.testing.assert_array_equal(np.sort(ix), np.arange(588))
            self.assertFalse((ix == np.arange(588)).any())

    def test_policy(self):
        rows = [dict(id=str(i), role=str(i % 2)) for i in range(8)]
        d = donor(rows)
        self.assertFalse(np.any(d == np.arange(8)))
        self.assertTrue(np.all(d % 2 == np.arange(8) % 2))
        heat = np.random.default_rng(7).normal(size=(8, 400)).astype(np.float32)
        order = proposals(heat, rows)
        for name, priority in order.items():
            smaller = np.zeros((8, 3136), bool)
            for n in (98, 196, 343, 392):
                b = keep(priority, n)
                self.assertTrue(np.all(smaller <= b))
                self.assertTrue(np.all(b.sum(1) == 4 * n))
                smaller = b
        for key, (name, n, mode) in specs().items():
            if name not in ("center", "spread", "area", "mix"):
                continue
            sel = Selector(key, "cpu")
            kept = keep(order[name], n)
            ix = np.where(kept)[1].reshape(8, -1)
            ctx = auxiliary(ix, mode)
            for i, image in enumerate(heat):
                low = torch.from_numpy(image).view(10, 2, 10, 2).transpose(1, 2).reshape(-1)
                ids, extra = sel(low)
                np.testing.assert_array_equal(ids, ix[i])
                if mode == "only":
                    self.assertIsNone(extra)
                else:
                    np.testing.assert_array_equal(ctx[i], extra)
                    self.assertEqual(len(ids) + len(extra), 1372)
                    self.assertFalse(kept[i, ctx[i]].any())
                    self.assertEqual(len(np.unique(ctx[i])), ctx[i].size)


if __name__ == "__main__":
    unittest.main()
