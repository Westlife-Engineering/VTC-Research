"""Nontrivial counterexamples for the off-coordinate transfer preflight."""
import unittest

import numpy as np

from e002 import inc_axes as a


class Geometry(unittest.TestCase):
    @staticmethod
    def setup(scale):
        t = np.random.default_rng(42).normal(size=(5,16))
        e = [2,6,10]
        t[:,e] *= scale
        return t[:2],t[2:4],t[4:],e

    def test_feasible_witness(self):
        v,n,s,e = self.setup(.1)
        self.assertTrue(a.feasible(v,n,s,e)["eligible"])
        g,inner,h,b,_ = a.matrix(v,n,s,e)
        q = np.linalg.qr(h.T,mode="complete")[0][:,5:7].T
        w = b+np.linalg.cholesky(g-b@b.T)@q
        x = np.zeros_like(v)
        x[:,np.delete(np.arange(x.shape[1]),e)] = w
        np.testing.assert_allclose(x@x.T,g,atol=1e-12)
        np.testing.assert_allclose(x@np.vstack([v,n,s]).T,inner,atol=1e-12)
        self.assertFalse(x[:,e].any())

    def test_impossible_even_with_full_rank(self):
        v,n,s,e = self.setup(10)
        z = a.feasible(v,n,s,e)
        self.assertFalse(z["eligible"])
        self.assertLess(z["minimum"],-a.TOL)

    def test_singular_rejected(self):
        v,n,s,e = self.setup(.1)
        r = a.feasible(v,n,v[:1].copy(),e)
        self.assertFalse(r["eligible"])
        self.assertIsNone(r["minimum"])

    def test_zero_change_not_evidence(self):
        v,n,s,e = self.setup(0)
        with self.assertRaisesRegex(ValueError,"dose"):
            a.feasible(v,n,s,e)


if __name__=="__main__":
    unittest.main()
