import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_shift_input as shift


class TestShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = np.random.default_rng(42).integers(0, 256, (672,672,3), dtype=np.uint8)

    def test_direction_and_bounds(self):
        for dx,dy in [(28,-19), (-3,10), (14,0), (0,0), (0,29)]:
            q = np.roll(self.r, (dy,dx), axis=(0,1))
            row = shift.estimate(q,self.r)
            self.assertEqual((row["raw_dx"], row["raw_dy"]),(dx,dy))
            self.assertGreater(row["peak"],row["second"])
            self.assertEqual(row["accepted"],0<max(abs(dx),abs(dy))<=28)
            if row["accepted"]:
                self.assertEqual((row["dx"],row["dy"]),(dx,dy))
                self.assertAlmostEqual(row["proposed"],1)
                self.assertEqual(row["offgrid"],bool(dx%14 or dy%14))
            else:
                self.assertEqual((row["dx"],row["dy"]),shift.ZERO)

    def test_no_evidence(self):
        blank = np.zeros_like(self.r)
        row = shift.estimate(blank,blank)
        self.assertFalse(row["accepted"])
        self.assertIsNone(row["original"])
        with patch.object(shift,"phase",return_value=(1,1,.8,.1)):
            self.assertFalse(shift.estimate(self.r,self.r)["accepted"])

    def test_padding_and_pair_balance(self):
        d = (7,-21)
        arms = shift.arms(d)
        self.assertEqual(arms["grid14"],((0,0),(0,-28)))
        self.assertEqual(arms["rev"],((0,0),(-7,21)))
        a = np.arange(672*672).reshape(672,672)
        for delta in (d,(-7,21),(28,28),(-28,-28),shift.ZERO):
            actual = shift.move(a,delta)
            ix = [np.arange(672)-v for v in reversed(delta)]
            indices = [np.minimum(abs(t),1342-t) for t in ix]
            np.testing.assert_array_equal(actual,a[np.ix_(*indices)])
            np.testing.assert_array_equal(shift.central(actual),shift.central(a,delta))
        for idx in (0,1):
            self.assertCountEqual([arms[k][idx] for k in ("00","11")],
                                  [arms[k][idx] for k in ("01","10")])
        with self.assertRaises(AssertionError):
            shift.move(a,(29,0))

    def test_guard_and_independent_ring(self):
        mask = np.zeros((24,24))
        mask[2,2] = 1
        mask[23,23] = 1
        np.testing.assert_array_equal(np.flatnonzero(~shift.clear_blocks(mask)),[0,1,11,12,120])
        self.assertTrue(shift.clear_blocks(None).all())
        self.assertEqual(shift.RING.sum(),40)
        q = np.roll(self.r,(-6,4),axis=(0,1))
        q[84:588,84:588] = 0
        m, blocks = shift.diagnose(q,self.r,(4,-6),mask)
        self.assertAlmostEqual(m["10"]["ring"],1)
        self.assertEqual(m["10"]["overlap"],(672-4)*(672-6))
        self.assertEqual(m["11"]["overlap"],(672-8)*(672-12))
        self.assertEqual(m["10"]["clear_ring_n"],36)
        self.assertIsNone(blocks["10"][12])
        self.assertLess(m["rev"]["ring"],.1)

    def test_gate_requires_all_three_conditions(self):
        metrics = {k:dict(center=.5,ring=.1,clear_gain=None,clear_ring_gain=None)
                   for k in shift.arms(shift.ZERO)}
        rows = [dict(product=i%10,nonzero=True,within=True,accepted=i<60,offgrid=i<40,
                     peak=.2,second=.1,gap=.1,arms=metrics) for i in range(70)]
        self.assertTrue(shift.summarize(rows)["pass_min"])
        for field, fn in [("accepted",lambda i:i<59), ("offgrid",lambda i:i<39),
                          ("product",lambda i:i%9)]:
            changed = [dict(z,**{field:fn(i)}) for i,z in enumerate(rows)]
            self.assertFalse(shift.summarize(changed)["pass_min"])
