"""Verify compiled same-draw comparisons and numerical ties against the NumPy estimator."""
import unittest
import numpy as np
import te_joint as j


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        j.prepare()

    def exercise(self,n):
        rng=np.random.default_rng(231+n)
        base=rng.integers(0,10,(24,2001))
        neg=rng.integers(1,7,(24,2001))
        ranks=rng.integers(70,90,(24,2001))/100
        targets=(ranks,)if n==1 else(base,neg,ranks)
        pointers=[]
        den=np.full((n,2001),10000,np.int32)
        ix=rng.integers(0,30,(n,57),dtype=np.uint32)
        for _ in range(n):
            if n==1:
                v=rng.random((30,2001))
                v[:,0]=.91
            else:
                u=rng.integers(0,3,(30,2001),dtype=np.uint32)
                x=rng.integers(0,100,(30,2001),dtype=np.uint32)
                y=rng.integers(7900,9800,(30,2001),dtype=np.uint32)
                v=u+((x<2).astype(np.uint32)<<8)+(y<<16)
                v[:,0]=1+(9000<<16)
                v[:,1234]=1+(8900<<16)
            pointers.append([v])
        got=j.evaluate(ix,j.expand_ptr(pointers),den,j.reference(targets))
        vals=j.gather(pointers,ix,den)
        old=j.draw.compare_all(vals,targets,j.REF)
        for k,a in zip(('counts','against','mask'),old,strict=True):
            np.testing.assert_array_equal(got[k],a)

    def test_k(self):
        self.exercise(1)

    def test_vis(self):
        self.exercise(12)

    def test_mvt(self):
        self.exercise(15)


if __name__=='__main__':
    unittest.main()
