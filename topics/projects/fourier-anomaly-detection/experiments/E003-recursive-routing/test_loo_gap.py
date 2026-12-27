from unittest import TestCase
import numpy as np
from loo_gap import gap,crossfit


class GapTest(TestCase):
    def test_direction(self):
        # Asymmetry detects a mistaken transposed direction for reverse queries.
        d=np.broadcast_to(np.array([[0,.4,.6],[.2,0,.9],[.9,.8,0]],np.float32)[:,:,None],(3,3,576))
        row=gap(d,0,[1,2])
        self.assertEqual((row["ordinary"],row["symmetric"],row["cross_half"]),(0,.5,1))
        with self.assertRaises(AssertionError):
            gap(d,0,[0,2])

    def test_ties(self):
        d=np.ones((4,4,576),dtype=np.float32)
        self.assertEqual(gap(d,1,[0,2,3])["ordinary"],.5)
        self.assertEqual(gap(d,1,[0,2,3])["delta"],0)

    def test_symmetry(self):
        d=np.random.default_rng(42).integers(1,1000,size=(6,6,576)).astype("f")/1000
        rows=crossfit("test/a",d,list("abcdef"),dict(counts=[4,32],methods=["random","cover"],seed=42))
        self.assertTrue(all(r["q"] not in r["selected"] and r["delta"]>=0 for r in rows))
        self.assertAlmostEqual(sum(r["symmetric"] for r in rows if r["cap"]==32),6)
