"""J2b. Verify two independent identities and paired resampling."""
import unittest
import numpy as np
from lt import margin_scale as ms


class Scale(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[3,3,1],[-1,2,0],[0,0,0],[-2,-3,0],[1,-1,0]],float)
        self.w=ms.draws(np.array([1,1,1,2,2]),1433,110)

    def test_constant_scale(self):
        b=self.a.copy()
        b[:,:2]*=1.4
        out=ms.compare(np.stack([self.a,b]),self.w)
        for k in ("normalized","direction","pair_direction","group_direction","actual_four"):
            np.testing.assert_allclose(out[k],0,atol=1e-13)
        np.testing.assert_allclose(out["pair_scale"],out["gap"])

    def test_rotation(self):
        b=self.a.copy()
        b[:,0]=-b[:,0]
        a=np.stack([self.a,b])
        out=ms.compare(a,self.w)
        for k in ("scale","pair_scale","group_scale"):
            np.testing.assert_allclose(out[k],0.,atol=1e-13)
        self.assertEqual(ms.count_moves(a)["both_down"],1)
        self.assertEqual(ms.count_moves(a)["point_zero"],1)

    def test_no_scale(self):
        with self.assertRaises(ValueError):
            ms.compare(np.stack([self.a,self.a*0]),self.w)

    def test_group_resampling(self):
        self.assertTrue(np.array_equal(self.w[:,0],self.w[:,2]))
        np.testing.assert_allclose(self.w.sum(1),1)
        self.assertFalse(np.array_equal(self.w[:,2],self.w[:,3]))
