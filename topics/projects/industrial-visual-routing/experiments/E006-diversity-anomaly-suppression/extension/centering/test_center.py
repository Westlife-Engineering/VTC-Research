import unittest
from collections import Counter
import numpy as np
import center as c


class CenterCheck(unittest.TestCase):
    def test_directions(self):
        for key in c.g.CROSS:
            self.assertEqual(c.reverse(c.reverse(key)),key)
        self.assertEqual(Counter(c.POLICY[k]['changes'] for k in c.g.CROSS),
                         {1:738,2:2232,3:3024,4:1728,5:288})
        self.assertEqual(len(set(c.OVERLAP.values())),34)

    def test_switches(self):
        self.assertEqual(len(c.FIELDS),8864+2356-34)
        self.assertEqual(sum(v in c.g.CROSS for v in c.OVERLAP.values()),18)
        self.assertEqual(sum(c.POLICY[k]['gate']=='spread' for k in c.FIELDS),1178)
        self.assertEqual([len(c.columns(d)) for d in c.DS],[44977,44941,44977])

    def test_missing(self):
        self.assertEqual(sum(a.startswith('CT') for a in c.ABSENT),4)
        cols=set(c.columns('MVTec'))
        for key in c.ABSENT:
            self.assertIn(key,cols)
            for p in ('R_','A_','B_'):
                self.assertNotIn(p+key,cols)
        self.assertEqual(len(cols),44941)

    def test_score_algebra(self):
        rng=np.random.default_rng(31)
        u=rng.normal(size=(16,7))
        h=rng.normal(size=(16,7))
        d=rng.normal(size=7)
        g=h>0
        w=np.where(g,h,u)
        b,r,m=c.transform(w,u,g,d)
        np.testing.assert_allclose(w-r,b-u,rtol=0,atol=1.e-14)
        np.testing.assert_array_equal(m[~g],0)
        np.testing.assert_array_equal(r[~g],u[~g])
        np.testing.assert_array_equal(r[g],(h-d)[g])
        z,y,_=c.transform(w,u,g,np.zeros_like(d))
        np.testing.assert_array_equal(z,u)
        np.testing.assert_array_equal(y,w)

    def test_unobserved(self):
        v=np.arange(6.).reshape(3,2)
        with self.assertRaises(ValueError):
            c.transform(v,v,v>0,np.array([1.,np.nan]))

    def test_zero_precedence(self):
        low=np.array([-.7,.01,.1])
        delta=np.array([1.,0.,.05])
        proxy,centered,moved=c.transform(low+delta,low,np.ones(3,bool),delta)
        np.testing.assert_allclose(centered,low,atol=1.e-14)
        np.testing.assert_array_equal(proxy,low+delta)
        np.testing.assert_array_equal(moved,delta)


if __name__=='__main__':
    unittest.main()
