"""P29c real breakpoints, separate sides and actual action labels."""
import unittest
import numpy as np

import tf_profile as f


class Test(unittest.TestCase):
    def test_intervals(self):
        for a,b in [(-np.inf,.5),(.7,np.inf),(.7,.71),(.9,np.nextafter(.9,np.inf)),(0.,1.)]:
            x=f.number(a,b)
            self.assertTrue(a<x<=b and np.isfinite(x))

    def test_spans(self):
        x=dict(row=np.array([5,5,5,5,6,6,6,6]),side=np.array([0]*6+[1]*2),state=np.array([0,1,4,5,6,7,8,9]))
        l,r=f.spans(x)
        np.testing.assert_array_equal(l,[0,0,2,2,4,4,6,6])
        np.testing.assert_array_equal(r,l+1)

    def test_members(self):
        self.assertEqual(len(f.LEVELS),22)
        self.assertEqual(len(set(f.LEVELS)),22)
        self.assertLess(len(f.ts.UNION),256)
        self.assertEqual(f.ts.td.LABEL,('concentrated','diffuse'))


if __name__=='__main__':
    unittest.main()
