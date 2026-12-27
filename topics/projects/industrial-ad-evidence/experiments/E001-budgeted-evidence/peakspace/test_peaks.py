"""CPU tests of exact prefix and reported peak positions."""

import unittest
import numpy as np
from peakspace.peaks import ARMS, select, partition, certificates, localize, local_order, distance


class Peaks(unittest.TestCase):
    def test_cells(self):
        for n in (20, 24, 48, 56, 64):
            for arm in ARMS[:9]:
                labels, order, start, sizes = partition(arm, n)
                np.testing.assert_array_equal(labels[order], np.repeat(np.arange(len(sizes)), sizes))
                assert sizes.sum() == n * n
            assert np.array_equal(partition("g2", 20)[0], partition("physical10", 20)[0])
            assert len(partition("physical10", n)[3]) == 100

    def test_radius(self):
        n = 56
        base = np.zeros((2, n * n), np.float32)
        for j, i in enumerate((0, 28 * 56 + 21)):
            base[j, [i, i + n + 1, i + 2, i + 4]] = [1.0, 0.8, 0.6, 0.4]
        out = select(base, n, "far32")
        np.testing.assert_array_equal(np.diff(out.positions), np.full((2, 1), 2))
        np.testing.assert_allclose(out.score, 0.8)
        np.testing.assert_allclose(select(base, n, "heavy64").score, 0.85)
        np.testing.assert_allclose(distance(out.positions, n), 2 * 1024 / n)

    def test_margin(self):
        n = 20
        rng = np.random.default_rng(31107)
        x = rng.random((35, n * n)).astype(np.float32)
        x[0] = 1
        x[1] = np.round(x[1], 2)
        u = x + rng.random(x.shape) * 0.015
        for arm in ARMS:
            peak = select(x, n, arm)
            needed, work = certificates(x, u, peak, n, arm, 0.0002)
            assert needed[0] == n * n
            assert (work >= needed).all()
            if arm == "g2":
                y = x.reshape(len(x), 10, 2, 10, 2).max((2, 4)).reshape(len(x), -1)
                np.testing.assert_array_equal(peak.score, np.sort(y, axis=1)[:, -2:].astype(float).mean(1))

    def test_hit(self):
        x = np.zeros((3, 400), np.float32)
        x[:, 0] = 1
        x[:, 22] = 0.8
        mask = np.zeros_like(x)
        mask[0, 1] = 1
        mask[1, 22] = 1
        mask[2, 0] = 1
        p = select(x, 20, "g2")
        out = localize(p, "g2", np.arange(3), mask, 20)
        np.testing.assert_array_equal(out["first"], [False, False, True])
        np.testing.assert_array_equal(out["hit"], [False, True, True])
        assert out["box"].all()
        for ids in local_order(p.positions, 20):
            assert len(set(ids)) == 8


if __name__ == "__main__":
    unittest.main()
