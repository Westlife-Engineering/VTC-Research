"""Artificial checks for the normal-score matching rule. No experiment artifacts."""
import unittest
import numpy as np
from productmix.policy import bounded, margin, choose, risk


class NormalMargins(unittest.TestCase):
    def test_equivariance(self):
        x=np.array([2.,-3.,-1.])
        y=np.array([8.,-8.,1.])
        np.testing.assert_allclose(bounded(x+1.8,y+1.8),bounded(x,y)+1.8)
        z=np.column_stack([x,y])
        d=margin(z,np.array([1,2]))
        np.testing.assert_array_equal(d,np.array([[0.,0.],[2.,9.],[0.,0.]]))

    def test_identical_teacher(self):
        u=np.linspace(-1.,2.,16)
        data=dict(views=dict(a=(2*u+3)[:,None],b=np.column_stack([u,4*u+1.])),
                  teacher=np.column_stack([u,u]))
        for cross in (False,True):
            vals=risk(data,["a","b","a.b.mean.all"],np.arange(16),cross)
            np.testing.assert_allclose(vals,0.,atol=1.e-12)

    def test_nonadjacent_optimum(self):
        w=choose([3.,2.5,0.],[2.,3.,4.],3.)
        np.testing.assert_allclose(w,[.5,0.,.5])
        np.testing.assert_allclose(choose([1.,0.,2.],[1.,2.,3.],3.),[0.,1.,0.])
        np.testing.assert_allclose(choose([3.,2.5,0.],[2.,3.,4.],3.,False),[0.,1.,0.])


if __name__=="__main__":
    unittest.main()
