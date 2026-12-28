"""Synthetic DScale8b checks. No training or evaluation artifacts."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import rate_scale_motion as m


class Motion(unittest.TestCase):
    def test_common_motion_cancels(self):
        # Two arms both drift by 10. Their difference has no shared energy.
        x = torch.ones((2,2,1), dtype=torch.bfloat16)
        delta = torch.tensor([[[-4.], [2.]], [[-2.], [4.]]])
        new = (x + 10 + delta).bfloat16()
        repeat = x + 10
        base = m.fm.energy(x)
        row, raw, centered = m.movement(new, repeat, x, base)
        self.assertEqual(row["shared_fraction"], 0)
        self.assertAlmostEqual(row["between_fraction"], .1)
        self.assertAlmostEqual(row["within_fraction"], .9)
        self.assertAlmostEqual(row["centered"], math.sqrt(10))
        self.assertAlmostEqual(row["delta_cos_x"], 0)
        self.assertTrue(np.array_equal(raw, centered))
        arm, *_ = m.movement(new, x, x, base)
        self.assertAlmostEqual(arm["shared_fraction"], 100/110)
        self.assertAlmostEqual(arm["delta_cos_x"], 10/math.sqrt(110))

    def test_global_center_across_memberships(self):
        x = torch.tensor([1., 2., 3.]).view(3,1,1)
        y = x + torch.tensor([3., 3., 6.]).view(3,1,1)
        row, raw, centered = m.movement(y, x, x, m.fm.energy(x))
        parts = m.strata(raw, centered, np.array([True, True, False]))
        self.assertAlmostEqual(parts["seen_centered"], .75)
        self.assertAlmostEqual(parts["unseen_centered"], 2/3)
        self.assertAlmostEqual(parts["unseen_raw"], 2)
        self.assertAlmostEqual(row["relative"], math.sqrt(54/14))
        self.assertIsNone(m.strata(raw, centered, np.ones(3, dtype=bool))["unseen_raw"])

    def test_zero_and_writeback(self):
        x = torch.ones((1,2,1), dtype=torch.bfloat16)
        y = torch.tensor([257., 258.]).bfloat16().view_as(x)
        z = torch.tensor([.25, 1.]).bfloat16().view_as(x)
        row, *_ = m.movement(y,z,x,m.fm.energy(x))
        self.assertAlmostEqual(row["energy"], (255.75**2+257**2)/2)
        zero, *_ = m.movement(y,y,x,m.fm.energy(x))
        self.assertEqual(zero["centered"], 0.)
        self.assertIsNone(zero["shared_fraction"])
        self.assertIsNone(zero["delta_cos_x"])

    def test_step_and_route(self):
        rows = [dict(group_id=i, view_id=str(i)) for i in range(10)]
        self.assertEqual(m.memberships(rows,rows[:9]), [385]*8+[386,None])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            m.memberships(rows, rows+rows)
        with self.assertRaisesRegex(ValueError, "view or route"):
            m.memberships(rows, rows[1:])
        with self.assertRaisesRegex(ValueError, "view or route"):
            m.memberships(rows, [dict(group_id=0,view_id="other")])

    def test_product_recenter(self):
        x = torch.ones((3, 2, 1))
        y = x + torch.tensor([1., -1., 3.]).view(3,1,1)
        gap, *_ = m.movement(y, x, x, m.fm.energy(x), ["A", "A", "B"])
        self.assertAlmostEqual(gap["shared_fraction"], 3/11)
        self.assertEqual(gap["omit_min_shared"], 0)
        self.assertEqual(gap["omit_max_shared"], 1)
        self.assertEqual(gap["omit_majorities"], 1)

    def test_paired_measurement(self):
        x = torch.ones((2,2,1))
        ids = [dict(replay_step=577, product="A"), dict(replay_step=385, product="B")]
        points = {t:dict(length=3., norm=2.) for t in m.STEPS}
        pair = dict(study=3, arch="m512", lr=.0001, origin={}, new=points, replay=points)
        calls = [(x, dict(w=x*0))]
        for _ in m.STEPS:
            calls.extend([(x+1, dict(w=x)), (x-1, dict(w=-x))])
        arms, gaps, details = [], [], []
        with patch.object(m,"output",side_effect=calls):
            m.measure(pair,x,ids,arms,gaps,details)
        self.assertEqual([r["seen_n"] for r in gaps], [1,2])
        self.assertEqual([r["motion_cos"] for r in gaps], [-1,-1])
        self.assertEqual([r["delta_cos_x"] for r in arms], [1,-1]*2)
        self.assertEqual([r["centered"] for r in details], [0.]*4)


if __name__ == "__main__":
    unittest.main()
