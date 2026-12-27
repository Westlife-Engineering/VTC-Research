"""Local numerical tests, no real data, model or GPU."""

import unittest
import numpy as np
import torch
from reach.budget import SEEDS, Positions, supports, bank
from reach.attribute import partition, difference


class TestSupports(unittest.TestCase):
    def test_counts(self):
        masks = supports(392)
        for seed in SEEDS:
            for span, base in ((3, "local"), (5, "near5")):
                for method in ("random", "anchor"):
                    m = masks[f"{method}{span}.s{seed}"]
                    np.testing.assert_array_equal(m.sum(1), masks[base].sum(1))
                    if method == "anchor":
                        assert m.diagonal().all()
            assert (masks[f"hybrid5.s{seed}"] >= masks["local"]).all()
        assert masks["local"][0].sum() == 4 and masks["near5"][0].sum() == 9

    def test_direct(self):
        side = 140
        g = torch.Generator().manual_seed(310)
        n = (side // 28) ** 2
        x = torch.randn(n, 4, 16, generator=g)
        keys = bank(tuple(torch.randn(8, n, 4, 16, generator=g)))
        places = Positions(side, "cpu")
        ref, grid, ix = places.evaluate(keys, x)
        q = torch.nn.functional.normalize(x, dim=-1)
        dots = (q @ keys.T).reshape(n, 4, n, 32)
        for j, m in enumerate(supports(side).values()):
            valid = torch.from_numpy(m)
            out = 1 - dots.masked_fill(~valid[:, None, :, None], -torch.inf).amax((2, 3))
            torch.testing.assert_close(out.amax(-1), grid[j])
            if j < 3:
                torch.testing.assert_close(out, ref[j])
        assert torch.equal(ix.long(), dots.amax(-1).argmax(-1))

    def test_order(self):
        a = np.random.default_rng(71).uniform(size=(8, 3))
        effects = partition(a)
        np.testing.assert_allclose(effects.sum(0), a[7] - a[0])
        a = np.zeros((8, 3))
        a[7] = 1
        np.testing.assert_allclose(partition(a), 1 / 3)

    def test_scale(self):
        rng = np.random.default_rng(77)
        x = rng.random((40, 7))
        y = x * rng.uniform(0.2, 1, x.shape)
        m = rng.random((4, 7)) > 0.5
        args = (x, y, m, np.arange(16, 20), np.arange(20, 40))
        a, r = difference(*args, False)
        b, _ = difference(*args, True)
        assert r > 1
        np.testing.assert_array_equal(a[[0, 7]], b[[0, 7]])
        for j in range(4):
            assert np.all(a[j, :2] <= a[j + 4, :2])
            assert a[j, 2] == a[j + 4, 2]


if __name__ == "__main__":
    unittest.main()
