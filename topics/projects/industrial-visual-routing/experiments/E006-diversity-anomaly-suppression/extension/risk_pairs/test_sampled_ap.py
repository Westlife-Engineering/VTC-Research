import itertools
import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from sampled_ap import ap,curves,differences,ROUTES


class TestPairedAP(unittest.TestCase):
    def test_ties(self):
        y=np.array([True,False,True,False])
        x=np.array(list(itertools.product([1.,0.,-.5],repeat=4)))
        np.testing.assert_allclose(ap(y,x),[average_precision_score(y,v) for v in x],rtol=0.,atol=1.e-14)

    def test_masks(self):
        y=np.array([False,True,True,False])
        x=np.array([[0.,2.,3.],[2.,1.,-.1],[4.,0.,.5],[1.,4.,.5]])
        masks=np.array(list(itertools.product((False,True),repeat=4)))
        v=curves(y,x,masks,average_precision_score)
        np.testing.assert_array_equal(differences(v)[0,0],0)
        np.testing.assert_array_equal(differences(v)[-1,1],0)
        for k,(h,l) in ROUTES.items():
            np.testing.assert_allclose(v[k],[average_precision_score(y,np.where(m,x[:,h],x[:,l])) for m in masks])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ap(np.ones(5,bool),np.ones((1,5)))
