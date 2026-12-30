"""V9. Verify the full minimax optimum without assuming any greedy assignment."""
from itertools import permutations
import unittest

import numpy as np
import torch

from e002 import inc_distinct_op as op


class Distinct(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(13)
        for n in (4,5,8):
            costs = rng.integers(0,8,size=(20,4,n)).astype(float)
            costs[::2,:,4:] = np.inf
            for arr in (costs,op.rotate(costs)) if n%4==0 else (costs,):
                solo,true = op.bottleneck(arr)
                expected = np.min([arr[:,np.arange(4),k].max(1) for k in permutations(range(n),4)],0)
                np.testing.assert_array_equal(true,expected)
                np.testing.assert_array_equal(solo,costs.min(2).max(1))

    def test_shortage(self):
        arr = np.full((1,4,4),9.)
        arr[0,:3,:2] = 1.
        arr[0,3] = 0.
        a,b = op.bottleneck(arr)
        self.assertEqual((a[0],b[0]),(1.,9.))
        arr[:,:,2:] = np.inf
        with self.assertRaises(ValueError):
            op.bottleneck(arr)

    def test_independent_rotation(self):
        a = np.arange(2*4*12).reshape(2,4,12)
        b = op.rotate(a)
        for j in range(4):
            for i in range(3):
                u = slice(4*i,4*(i+1))
                np.testing.assert_array_equal(b[:,j,u],np.roll(a[:,j,u],j,axis=1))

    def test_neighbors(self):
        ids = op.columns()
        self.assertEqual(ids[0].tolist(),[0,1,24,25]+[576]*5)
        self.assertEqual(ids[25].tolist(),[0,1,2,24,25,26,48,49,50])
        # Test the gathered index against explicit support subrows at edges and in the interior.
        torch.manual_seed(19)
        x = op.unit(torch.randn(576,4,1280).bfloat16())
        y = op.unit(torch.randn(576,4,1280).bfloat16())
        score = op.score(x,op.lookup(y,ids),ids)
        for i in (0,1,25,555,575):
            keys = torch.cat([y[j] for j in ids[i] if j<576],dim=0)
            dist = (1-x[i]@keys.T).numpy()[None]
            solo,expected = op.bottleneck(dist)
            self.assertAlmostEqual(score["unique"][i],expected[0],places=5)
            self.assertAlmostEqual(score["replay"][i],solo[0],places=5)


if __name__=="__main__":
    unittest.main()
