import unittest
import numpy as np
from cs_factor import shapley,hybrids


class ResponseSuite(unittest.TestCase):
    def test_interaction(self):
        v=np.arange(16)
        y=(v&1)*4+((v&6)==6)*3-((v&14)==14)*6
        e=shapley(y[:,None])
        np.testing.assert_array_equal(e[:,0],[4,-.5,-.5,-2])

    def test_hybrids(self):
        from thresholds import metrics
        y=np.array([0,0,1,1,2,2])
        b=np.array([[1.,3.,2.,3.,0.,1.],[0.,2.,0.,3.,1.,2.]])
        w=4.-b
        cut=(np.array([1.,2.]),np.array([2.,1.]))
        v,t,a=hybrids(b,w,*cut,y,metrics)
        for i in range(16):
            cols=np.stack([w[:,j]if i&(2<<k) else b[:,j]for j,k in enumerate(y)],axis=1)
            np.testing.assert_allclose(v[:,i],metrics(cols,cut[i%2],y),rtol=0,atol=1e-14)
            np.testing.assert_array_equal(t[:,i].sum(-1),(cols==cut[i%2][:,None]).sum(-1))
        np.testing.assert_allclose(a.sum(1),v[:,-1]-v[:,0],rtol=0,atol=1e-14)


if __name__=='__main__':
    unittest.main()
