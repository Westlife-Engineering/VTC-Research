import unittest
import numpy as np
import su_grid as h


class Surface(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(len(h.labels()),8)
        for i,k in enumerate(h.LINES):
            a,b,c,y=h.g.ACTIONS[k]
            self.assertEqual((a,b,c),h.TRIPLES[i])
            self.assertEqual(y,'concentrated')

    def test_equality(self):
        x=np.arange(5*len(h.ENDPOINTS)).reshape(5,-1)
        cp=np.array([.44,.445,.445,.4449,.446])
        v=h.combinations(x,cp,.445)
        for j,(lo,up,other)in enumerate(h.EIDS):
            self.assertTrue(np.array_equal(v[:,j],x[:,lo]))
            self.assertTrue(np.array_equal(v[:,j+8],x[np.arange(5),[other,up,up,other,up]]))

    def test_nested(self):
        rng=np.random.default_rng(27)
        c=rng.integers(-10,9,(47,len(h.ENDPOINTS)))/8.
        t=rng.integers(-10,9,(19,len(h.ENDPOINTS)))/8.
        y=np.array([0,1,2]*6+[0],np.int8)
        z=[rng.integers(0,8,len(q)).astype(float)for q in(c,t)]
        cp=[rng.integers(-2,6,len(q)).astype(float)for q in(c,t)]
        item=dict(y=y,indices=(np.arange(47),np.arange(19)),scores=(c,t),c=cp)
        sig={('cal',h.V):z[0],('test',h.V):z[1]}
        right=np.r_[np.unique(np.concatenate(z)),np.inf]
        obj=h.Product(h.V,item,sig,right)
        dc=np.zeros((8,len(right),7),np.int16)
        dr=np.zeros((8,len(right),6),np.longdouble)
        for v in (1.,1.,-np.inf,4.,np.inf,0.):
            obj.update(v,dc,dr)
            self.assertTrue(np.array_equal(np.cumsum(dc,axis=1),obj.cnt))
            self.assertTrue(np.allclose(np.cumsum(dr,axis=1),obj.rank,rtol=0.,atol=1e-14))
            for j,(lo,up,b)in enumerate(h.EIDS):
                for k,u in enumerate(right):
                    cal,test=(x[np.arange(len(x)),np.where(w<u,lo,np.where(r>=v,up,b))]
                            for x,w,r in zip((c,t),z,cp,strict=True))
                    q=np.sort(cal)[44]
                    keep=test>q
                    self.assertEqual(obj.cnt[j,k,0],(keep&(y==1)).sum())
                    self.assertEqual(obj.cnt[j,k,1],(keep&(y==0)).sum())

if __name__=='__main__':
    unittest.main()
