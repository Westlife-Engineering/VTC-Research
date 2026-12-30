"""CPU tests of the crossed donor design and seam controls."""
import unittest

import numpy as np
import torch

from e002.inc_seam import cell, compose, design, edges, footprint, jumps, match_shape, processor_rows, zone
from e002.inc_seam_audit import effects


class SeamTests(unittest.TestCase):
    def test_mask_mapping(self):
        fg = np.zeros((1024, 1024), dtype=bool)
        fg[21, 21] = True  # A single source pixel spans the first 14px boundaries on both axes.
        result = footprint(fg)
        self.assertEqual(result["core"], [0, 1, 48, 49])
        self.assertEqual({cell(i) for i in result["core"]}, {0})
        self.assertEqual(edges(result["core"])[1], 4)
        self.assertEqual(processor_rows([0, 1, 48, 49, 2, 2303]), [0, 1, 2, 3, 4, 2303])
        fg[1023, 1023] = True
        self.assertIn(575, footprint(fg)["merger"])

    def test_seams(self):
        white, black = torch.full((672, 672), 255.), torch.zeros(672, 672)
        edges_of_one, clipped = edges([49])
        self.assertEqual(clipped, 0)
        self.assertTrue((jumps(white, black)[edges_of_one] == 255).all())
        ramp = torch.arange(672).float().expand(672, 672)
        self.assertEqual(jumps(ramp, ramp)[edges_of_one].tolist(), [0., 0., 1., 1.])
        self.assertEqual(edges([0])[1], 2)

    def test_fixed_boundary(self):
        px = {k: torch.full((2304, 6), float(i)) for i, k in enumerate("NHV")}
        reg = zone([49], [0, 1, 2, 48, 49, 50, 96, 97, 98])
        vh, _ = compose(px, reg, "VH")
        hh, _ = compose(px, reg, "HH")
        self.assertEqual((vh != hh).any(1).nonzero().flatten().tolist(), processor_rows(reg["core"]))
        self.assertTrue((vh[processor_rows(reg["ring"])] == 1).all())
        self.assertEqual(int((vh != px["N"]).any(1).sum()), len(reg["B"]))

    def test_control_and_design(self):
        reg = zone([49], [0, 1, 2, 48, 49, 50, 96, 97, 98])
        costs = {k: torch.zeros(4*2304) for k in ("VN", "HN", "NN")}
        other, info = match_shape(reg, costs, {"HN": torch.zeros(2304)})
        dx, dy = info["dx_dy_subpatch"]
        self.assertEqual((dx % 2, dy % 2), (0, 0))
        self.assertFalse(set(reg["B"]) & set(other["B"]))
        self.assertEqual(len(reg["merger"]), len(other["merger"]))
        self.assertTrue(all((a % 48 + dx, a // 48 + dy) == divmod(b, 48)[::-1]
                            for a, b in zip(reg["B"], other["B"])))
        self.assertEqual(len(set(design("ad", "pair"))), 17)

    def test_antisymmetric_signal(self):
        r = effects(dict(NN=0., HH=1., HV=8., VH=9., VV=4.))
        self.assertEqual(r["core_H"], 8.)
        self.assertEqual(r["core_V"], -4.)
        self.assertEqual(r["core"], 2.)
        self.assertEqual(r["ring"], 1.)
        self.assertEqual(r["cross_excess"], 6.)
        self.assertEqual(r["donor_total"], r["core"] + r["ring"])


if __name__ == "__main__":
    unittest.main()
