"""CPU-only checks of M3 geometry, BF16 replay and paired readout."""
import math
import unittest

import torch

from e002.inc_equalpatch import ANGLE, ARMS, LINEAR, REAL, arms, design, rounded
from e002.inc_equalpatch_check import compare_dose, dose_summary, effects, geometry, positions, summarize
from e002.runlog import tensor_digest


class EqualPatch(unittest.TestCase):
    def test_rotation_and_linear(self):
        x = torch.tensor([[[3, 0, 0]], [[0, 4, 0]], [[2, 0, 2]]], dtype=torch.bfloat16)
        ideal, angle, length = design(x, "id", "N", [55])
        self.assertAlmostEqual(angle.item(), math.pi/4)
        self.assertAlmostEqual(length.item(), math.sqrt(5))
        c = 3/math.sqrt(2)
        torch.testing.assert_close(ideal["angle_target"], torch.tensor([[c, c, 0]], dtype=torch.double))
        torch.testing.assert_close(ideal["angle_sibling"], torch.tensor([[c, 0, c]], dtype=torch.double))
        self.assertTrue(torch.equal(ideal["linear_sibling"], x[2]))
        self.assertAlmostEqual(float(ideal["linear_target"][0, 1]), math.sqrt(5)*.8)
        actual, doses = geometry(x, "id", "N", [55])
        self.assertEqual(set(actual), set(ARMS))
        self.assertTrue(all(y.dtype == torch.bfloat16 for y in actual.values()))
        self.assertAlmostEqual(doses["linear_rms"][0], math.sqrt(5/3))
        self.assertNotEqual(doses["arms"]["angle_target"]["norm_l2"][0], 3.)

    def test_joint_no_op_and_linear_boundary(self):
        # Zero receiver, zero target, antipodal sibling, equal target and parallel target.
        x = torch.tensor([[[0,0], [1,0], [1,0], [1,0], [1,0]],
                          [[1,0], [0,0], [0,1], [1,0], [2,0]],
                          [[0,1], [0,1], [-2,0], [0,1], [0,1]]], dtype=torch.bfloat16)
        actual, dose = geometry(x, "a", "V", list(range(5)))
        self.assertEqual(dose["theta_rad"], [0]*5)
        for a in ANGLE:
            self.assertTrue(torch.equal(x[0], actual[a]))
        for a in LINEAR:
            self.assertTrue(torch.equal(x[0, 3], actual[a][3]))
            self.assertFalse(torch.equal(x[0, 2], actual[a][2]))
        self.assertEqual(arms({"cells": []}), ("base",))
        z = torch.tensor([[-0., 1.]], dtype=torch.bfloat16)
        self.assertEqual(tensor_digest(rounded(z, torch.tensor([[0., 1.00001]]))), tensor_digest(z))

    def test_random_physical_cell_and_swap(self):
        rng = torch.Generator().manual_seed(231)
        x = torch.randn((3, 3, 3584), generator=rng, dtype=torch.bfloat16)
        a, dose = geometry(x, "q", "N", [2, 4, 9])
        b, _ = geometry(x[[0, 2, 1]], "q", "N", [2, 4, 9])
        c, _ = geometry(x[:, 1:2], "q", "N", [4])
        d, _ = geometry(x, "q", "V", [2, 4, 9])
        self.assertTrue(torch.equal(a["angle_target"], b["angle_sibling"]))
        self.assertTrue(torch.equal(a["linear_target"], b["linear_sibling"]))
        self.assertTrue(torch.equal(a["angle_random"], b["angle_random"]))
        self.assertTrue(torch.equal(a["angle_random"][1], c["angle_random"][0]))
        self.assertFalse(torch.equal(a["angle_random"], d["angle_random"]))
        changed = {k: int((v != x[0]).any(-1).sum()) for k, v in a.items()}
        stats = dose_summary([dict(eligible=3, doses=dict(N=dose,V=dose), changed=dict(N=changed,V=changed))])
        self.assertEqual(stats["changed"]["angle_target"], 6)
        self.assertLess(stats["angle"]["angle_rad"]["max_abs"], .008)
        self.assertLess(stats["linear"]["delta_rms"]["max_abs"], .02)

    def test_wrong_units_and_data(self):
        compare_dose(dict(delta_rms=[.5]), dict(rms=[.25]))
        with self.assertRaises(ValueError):
            compare_dose(dict(delta_rms=[.5]), dict(rms=[.5]))
        x = torch.full((len(REAL), 2, 4), 1., dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            design(x, "id", "V", [7, 7])
        x[0, 1, 0] = math.nan
        with self.assertRaises(ValueError):
            design(x, "id", "V", [7, 9])

    def test_positions(self):
        for m, length, last in (("ad", 1408, 255), ("qwen", 1208, 103)):
            pos = positions(m)
            self.assertEqual(pos.shape, (3, 1, length))
            self.assertEqual(pos.max(), last)
            self.assertEqual(pos[:, 0, 590].tolist(), [15, 38, 38])
        self.assertEqual(positions("ad")[:, 0, 690].tolist(), [15, 114, 114])

    def test_both_directions_and_denominators(self):
        m = {s: dict.fromkeys(ARMS, 0.) for s in "NV"}
        m["N"].update(angle_target=4, angle_sibling=1)
        m["V"].update(angle_target=-1, angle_sibling=3)
        effect = effects(m)
        self.assertEqual(effect["angle"], dict(insert=3, remove=4, local=3.5))
        self.assertEqual(effect["target_random"]["local"], 2.5)
        first = {s: dict.fromkeys(ARMS, "No") for s in "NV"}
        first["N"]["angle_target"] = "Yes"
        first["V"]["angle_sibling"] = None
        summary = summarize([dict(eligible=1, first=first, effects=effect), dict(eligible=0)])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["angle"]["N"], {"No->Yes": 1})
        self.assertEqual(summary["angle"]["V"], {"invalid->No": 1})
        self.assertEqual(summary["angle"]["local"]["n"], 1)
        self.assertEqual(summary["angle"]["both_positive"], 1)


if __name__ == "__main__":
    unittest.main()
