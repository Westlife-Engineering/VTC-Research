import unittest
import math

import torch
import prefix_features as f


class Features(unittest.TestCase):
    def test_identical_direction_for_all_rows(self):
        q=torch.zeros(576,3584,dtype=torch.bfloat16)
        q[:,0]=torch.arange(1,577)
        self.assertEqual(f.features(q,list(range(72))),dict(radius=0.,mean=0.,shift=0.))

    def test_cosines_and_offset(self):
        q=torch.zeros(576,3584,dtype=torch.bfloat16)
        q[:,0]=1
        q[289,1]=1
        q[300,0]=-1
        out=f.features(q,list(range(72)))
        self.assertEqual(out["radius"],2)
        self.assertLess(out["shift"],.00001)
        self.assertAlmostEqual(out["mean"],(3-1/math.sqrt(2))/576,8)
        alt=f.features(q,list(range(288,360)))
        self.assertEqual(alt["shift"],out["radius"])
        self.assertEqual(alt["radius"],out["shift"])

    def test_reject(self):
        q=torch.zeros(576,3584,dtype=torch.bfloat16)
        for i in ([0]*72,list(range(73)),list(range(72)),list(range(-1,71))):
            with self.assertRaises(ValueError):
                f.features(q,i)
        q.fill_(1)
        q[400,1]=float("inf")
        with self.assertRaises(ValueError):
            f.features(q,list(range(72)))
