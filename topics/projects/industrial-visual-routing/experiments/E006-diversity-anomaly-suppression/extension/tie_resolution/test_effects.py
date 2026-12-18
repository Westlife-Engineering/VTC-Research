import unittest
import numpy as np
from tie_effects import evaluate


def direct(y,s):
    return np.mean([y[s>=z].mean() for z in s[y==1]])


class Blocks(unittest.TestCase):
    def test_equal(self):
        y=np.array([0,0,1,0])
        h=np.array([0,0,1,0])
        raw,groups,c,p=evaluate(y,h,np.zeros(4),1.e-9)
        np.testing.assert_allclose(raw,[.25,1,.25,1,.25,.25,1,.25,.25,.75,0,0],atol=1e-15)
        self.assertEqual(c[0,0,2],3)
        self.assertEqual(groups[0,7],.25)

    def test_zero(self):
        y=np.array([1,0,0,1,0])
        x=np.array([0.,.125,.125,-1.e-9,0.])
        v,_,c,_=evaluate(y,1-y,x,0.)
        self.assertEqual(int(c.sum()),0)
        self.assertEqual(v[0],v[3])
        np.testing.assert_array_equal(v[-3:],0.)

    def test_near(self):
        y=np.array([0,1,0])
        v,_,c,_=evaluate(y,y,np.array([1.e-8,0.,-1.]),1.e-7)
        self.assertEqual(c[0,1,2],1)
        np.testing.assert_allclose(v[-3:],[0,.5,0],atol=1e-15)

    def test_merge(self):
        y=np.array([0,1,1])
        v,_,c,_=evaluate(y,np.array([1,0,0]),np.array([-.125,0.,1.]),.125)
        self.assertEqual(c[0,2,0],1)
        self.assertAlmostEqual(v[3],5/6.)
        np.testing.assert_allclose(v[-3:],[0,0,-1/6],atol=1e-15)

    def test_ordinal(self):
        rng=np.random.default_rng(141)
        for _ in range(50):
            y=rng.integers(0,2,25)
            h=rng.integers(0,2,25)
            x=rng.integers(-2,3,25)/8+rng.integers(0,2,25)*1.e-8
            v,_,c,t=evaluate(y,h,x,rng.choice([0.,1.e-8,-1.e-9,.05,.125,-1.]))
            np.testing.assert_allclose(v[:3],[direct(y,x),direct(y,x+h*1.e-12),direct(y,x-h*1.e-12)])
            np.testing.assert_allclose(t.sum(0),np.r_[v[0],v[3],v[-3:]],atol=1e-14)

    def test_shape(self):
        y=np.array([0,1,0])
        with self.assertRaises(ValueError):
            evaluate(y,y,np.zeros(2),0.)
        with self.assertRaises(ValueError):
            evaluate(y,y,np.array([.02,0.,0.]),.05)


if __name__=='__main__':
    unittest.main()
