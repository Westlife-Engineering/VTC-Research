import unittest
import numpy as np
from contextual.ridge import variants,masks,matrix
from retrieval.cells import plan
from vision.analyze import reduce


class Context(unittest.TestCase):
    def test_ridge(self):
        rng=np.random.default_rng(123)
        raw=rng.normal(size=(20,196))
        fit=np.arange(8)
        y=raw-raw[fit].mean(0)
        learn=y[fit]
        v=variants(raw,fit,14)
        far,near=masks(14,1)
        for key,mask,target in [("far",far,learn),("near",near,learn),("wrong",far,np.roll(learn,1,axis=0))]:
            for j in (0,15,67,195):
                use=mask[j]>0
                a=learn[:,use]
                lam=np.sum(a*a)/7
                beta=np.linalg.solve(a.T@a+lam*np.eye(use.sum()),a.T@target[:,j])
                np.testing.assert_allclose(y[:,j]-y[:,use]@beta,v[key][:,j],rtol=0,atol=1.e-10)
        raw[16,0]+=1
        shifted=variants(raw,fit,14)
        for key in ("far","near","wrong"):
            self.assertAlmostEqual(shifted[key][16,0]-v[key][16,0],1.,places=12)
        np.testing.assert_array_equal(matrix(np.zeros_like(learn),y,far,learn,1.),np.zeros_like(y))

    def test_exact_top2(self):
        rng=np.random.default_rng(99)
        a=rng.integers(-2,9,size=(17,196,4,8)).astype(float)
        a[0]=2
        a[1,0:10,:,-1]=-8
        oracle=np.min(a,axis=-1)
        for r in (1,2,4,8):
            upper=a[...,:r].min(-1)
            order=np.argsort(-upper.max(-1),axis=1,kind="stable")
            for k in (2,5,16,196):
                z,c,lo=plan(upper,k,oracle,order)
                np.testing.assert_array_equal(z,reduce(oracle.max(-1),2))
                self.assertTrue(np.all(lo<=z))
                self.assertTrue(np.all(c[2]<=196))
                self.assertTrue(np.all(c[3:]>=c[2]))


if __name__=="__main__":
    unittest.main()
