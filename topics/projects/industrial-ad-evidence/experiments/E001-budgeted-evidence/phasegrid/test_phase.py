"""Small synthetic support and alignment checks."""

import unittest
import torch
import numpy as np
from phasegrid.grid import memory, phases
from phasegrid.parts import cell, contrast
from phasegrid.score import split, group4, support_index, queries, region


class TestPhase(unittest.TestCase):
    def test_geometry(self):
        for side in (336, 392):
            g = side // 14
            idx = support_index(side)
            cell = np.arange(g * g)
            nw = (cell // g) * 2 * 2 * g + (cell % g) * 2
            np.testing.assert_array_equal(idx, nw[:, None] + np.array([0, 1, 2 * g, 2 * g + 1]))
            self.assertEqual(len(np.unique(idx)), 4 * g * g)
            grid = np.arange(g * g)[None]
            np.testing.assert_array_equal(split(group4(grid, side), side), grid)

    def test_query(self):
        x = np.array(
            [[[[9.0, 3.0, 8.0, 4.0], [7.0, 2.0, 6.0, 1.0], [2.0, 8.0, 1.0, 8.0], [3.0, 9.0, 6.0, 8.0]]]]
        )
        d, p = queries(x, "all", "all")
        self.assertEqual(float(d.item()), 3.0)
        self.assertEqual(int(p.item()), 0)
        self.assertEqual(float(queries(x, "01", "10")[0].item()), 6.0)
        self.assertEqual(float(queries(x, "all", "11")[0].item()), 8.0)
        self.assertEqual(int(queries(x, "all", "11")[1].item()), 2)

    def test_projection(self):
        rng = np.random.default_rng(77)
        n = 100
        z = rng.normal(size=(3, n))
        y = np.broadcast_to(np.arange(n), (3, n))
        m, k = region(z, y, 140, True)
        np.testing.assert_array_equal(m, np.take_along_axis(z, k, 1))
        np.testing.assert_array_equal(m, group4(z, 140).max(-1))

    def test_full_factorial(self):
        codes = [cell(i) for i in range(16)]
        self.assertEqual(len(set(codes)), 16)
        assert codes[3] == ("native", "native", "q1r1")
        assert codes[12] == ("up", "up", "q4r4")
        v = np.zeros((16, 2))
        for i in range(16):
            v[i, 0] = (i & 1) + 2 * (i & 8 > 0)
            v[i, 1] = i == 15
        np.testing.assert_allclose(contrast(v)[:, 0], [1, 0, 0, 2])
        np.testing.assert_allclose(contrast(v)[:, 1], 0.25)

    def test_memory(self):
        rng = torch.Generator().manual_seed(11)
        ref = torch.randn(8, 9, 4, 16, generator=rng)
        test = torch.randn(9, 4, 16, generator=rng)
        observed = phases(test, memory(tuple(ref)))
        unit = lambda x: torch.nn.functional.normalize(x, dim=-1)
        direct = 1 - torch.einsum("ijd,rkbd->ijrkb", unit(test), unit(ref)).amax((2, 3))
        torch.testing.assert_close(direct, observed)


if __name__ == "__main__":
    unittest.main()
