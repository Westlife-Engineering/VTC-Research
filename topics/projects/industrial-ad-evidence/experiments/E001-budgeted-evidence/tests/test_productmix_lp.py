"""Toy, label-free checks of DINO27e1 simplex and weighted tail conventions."""
import unittest
import numpy as np
from productmix.upper import lp, quantile


class Weights(unittest.TestCase):
    def test_crossed_choices(self):
        value=np.array([[3.,0.],[0.,5.]])
        constraints=[(np.ones_like(value),2.)]
        self.assertEqual((value*lp(value,constraints)).sum(),8.)
        self.assertEqual((value*lp(value,constraints,True)).sum(),5.)

    def test_incompatible_local_cap(self):
        value=np.ones((2,3))
        cost=np.array([[3.,4.,5.],[1.,2.,3.]])
        global_only=[(cost,4.)]
        self.assertIsNotNone(lp(value,global_only))
        local=global_only+[(cost*np.array([[1.],[0.]]),2.)]
        self.assertIsNone(lp(value,local))

    def test_weighted_inverse(self):
        x=np.array([1.,30.,40.])
        self.assertEqual(quantile(x,np.array([.95,.01,.04])),1.)
        self.assertEqual(quantile(x,np.array([.949,.011,.04])),30.)
        value=np.array([[0.,1.]])
        time=np.array([[1.,40.]])
        w=lp(value,[(time>1.,.05)])
        self.assertAlmostEqual(w[0,1],.05)
        self.assertEqual(quantile(time.ravel(),w.ravel()),1.)


if __name__=="__main__":
    unittest.main()
