"""CPU-only checks for input scope, shape controls and orientation."""
import unittest

import torch

from e002.inc_pixel import calc_pixel, design, merge_states, pixel_rows, translated
from e002.inc_pixel_audit import effects


class PixelTests(unittest.TestCase):
    def test_raster(self):
        cells = [0, 23, 24, 575]
        self.assertEqual(pixel_rows(cells), [0, 1, 2, 3, 92, 93, 94, 95, 96, 97, 98, 99,
                                            2300, 2301, 2302, 2303])
        px = dict(N=torch.zeros(2304, 2), V=torch.ones(2304, 2))
        px["V"][1] = 0
        n, plan = calc_pixel(px, "N", cells)
        v, reverse = calc_pixel(px, "V", cells)
        self.assertEqual(plan["subpatch_changes"], [r for r in pixel_rows(cells) if r != 1])
        self.assertEqual(reverse["subpatch_changes"], plan["subpatch_changes"])
        self.assertTrue(torch.equal(n + v, px["V"]))

    def test_same_shape(self):
        source = [22, 23, 47, 95]
        difference = torch.zeros(576)
        difference[source] = 1
        target, stats = translated(source, difference)
        self.assertEqual((target, stats), translated(source, difference))
        self.assertFalse(set(source) & set(target))
        delta = tuple(stats["dx_dy"])
        self.assertTrue(all((t % 24 - s % 24, t // 24 - s // 24) == delta for s, t in zip(source, target)))
        self.assertEqual(stats["rms_mae"], 1.)
        with self.assertRaises(ValueError):
            translated([0, 575], difference)

    def test_post_merger(self):
        x, p = torch.zeros(10, 2), torch.ones(10, 2)
        p[5] = 0
        y, response = merge_states(x, p, [2, 5, 8])
        self.assertEqual(response, dict(inside=[2, 8], outside=[0, 1, 3, 4, 6, 7, 9]))
        self.assertTrue(torch.equal(y["PX"] + y["XP"], p))
        self.assertTrue(torch.equal(y["PP"], p))

    def test_contrasts(self):
        m = dict(XX=-2., PX=0., XP=1., PP=6.)
        a = effects(m, "N")
        self.assertEqual(a["total"], 8.)
        self.assertEqual(a["inside_only"], 2.)
        self.assertEqual(a["outside_only"], 3.)
        self.assertEqual(a["interaction"], 3.)
        self.assertEqual(a["inside"] + a["outside"], a["total"])
        self.assertEqual(effects({k: -v for k, v in m.items()}, "V"), a)
        for model in ("qwen", "ad"):
            self.assertEqual(len(set(design(model, "p"))), 20)


if __name__ == "__main__":
    unittest.main()
