import unittest
import torch
import numpy as np
from bank.router import normalize
from e007.features import leave_image_out
from support_pairs import tap_pairs,pool


class Tests(unittest.TestCase):
    def test_reference_identity(self):
        x=normalize(torch.randn((6,20,13),generator=torch.Generator().manual_seed(17)))
        d=tap_pairs(x)
        self.assertTrue(np.isposinf(d[np.arange(6),np.arange(6)]).all())
        for indices in ([0,1,2,3,4,5],[0,3,5],[1,2]):
            np.testing.assert_array_equal(pool(d,indices,indices),leave_image_out(x[indices]))
        for bad in ([2,2],[-1],[6],[1.0],[]):
            with self.assertRaises(AssertionError):pool(d,[0],bad)
        with self.assertRaises(AssertionError):pool(d,[2],[2])

    def test_aggregation_order(self):
        p=np.ones((3,3,4),np.float32)
        p[np.arange(3),np.arange(3)]=np.inf
        p[0,1,:2]=0;p[0,2,2:]=0
        self.assertEqual(pool(p,[0],[1,2]).item(),0)
        self.assertEqual(p[0,1:].max(1).min(),1)


if __name__=="__main__":unittest.main()
