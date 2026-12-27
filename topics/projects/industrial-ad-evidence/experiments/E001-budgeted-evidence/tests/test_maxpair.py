import unittest
import numpy as np
from mapfusion.maxpair import optimize,prefix
from peakspace.peaks import select


class MaxPair(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(551)
        for n in (4,7,10,16):
            for r in (32,128,256,360):
                d=rng.integers(-3,4,size=(60,n*n)).astype(float)
                opt=optimize(d,n,r)
                orders=np.argsort(-d,axis=1,kind="stable")
                a,b=np.triu_indices(n*n,1)
                for u,order,pair,z in zip(d,orders,opt.positions,opt.score,strict=True):
                    y,x=np.divmod(order,n)
                    valid=((x[a]-x[b])**2+(y[a]-y[b])**2)*1024**2>(r*n)**2
                    j=np.argmax(np.where(valid,u[order[a]]+u[order[b]],-np.inf))
                    i0,i1=order[a[j]],order[b[j]]
                    self.assertEqual(pair.tolist(),[i0,i1])
                    self.assertEqual(z,(u[i0]+u[i1])/2)

    def test_nonmonotone(self):
        n=56
        a=np.zeros((1,n*n))
        a[0,1:4]=[9,10,9]
        self.assertEqual(select(a,n,"far32").score.item(),5)
        self.assertEqual(optimize(a,n,32).score.item(),9)
        a[0,2]=-np.inf
        self.assertEqual(select(a,n,"far32").score.item(),9)
        self.assertEqual(optimize(a,n,32).score.item(),9)
        self.assertEqual(prefix(56,32),10)
        self.assertEqual(prefix(42,32),6)

    def test_monotone(self):
        rng=np.random.default_rng(993)
        for n in (42,48,56):
            d=rng.normal(size=(200,n*n))
            opt=optimize(d,n,32)
            greedy=select(d,n,"far32")
            self.assertTrue((opt.score>=greedy.score).all())
            u=d-rng.random(d.shape)*.001
            self.assertTrue((optimize(u,n,32).score<=opt.score).all())
