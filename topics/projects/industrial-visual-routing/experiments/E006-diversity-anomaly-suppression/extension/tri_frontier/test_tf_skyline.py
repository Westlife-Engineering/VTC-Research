"""P29c compare exact maxima with independent all-pairs tests."""
import unittest
import numpy as np
import tf_skyline as t


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=t.native()
        cls.lib=cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None,None,None)

    def trial(self,data):
        a=np.ascontiguousarray(data,dtype=np.int64)
        order=t.order(a,self.lib)
        out,first=t.solve(a,order,self.lib)
        z=a[order]
        g=z[:,None,:4]-z[None,:,:4]
        r=z[:,None,4:]-z[None,:,4:]
        alarm=(g>=0).all(2)&(g>0).any(2)
        rank=(r>=0).all(2)&(r>0).any(2)
        predicates=(alarm,rank&(g==0).all(2),((g>=0).all(2)&rank)|(alarm&(r>=0).all(2)))
        for j,x in enumerate(predicates,1):
            np.testing.assert_array_equal(out[:,j]>=0,x.any(0))
        self.assertEqual(first.sum(),len(set(tuple(row[:4])for row in a)))
        self.assertEqual((out[:,0]==order).sum(),len(set(tuple(row)for row in a)))

    def test_mixed(self):
        rng=np.random.default_rng(4906)
        for n in (0,1,50,300):
            for bins in (2,3,10):
                self.trial(rng.integers(0,bins,(n,7)))

    def test_fixed(self):
        a=np.zeros((450,7),np.int64)
        a[:,4:]=np.random.default_rng(297).integers(0,20,(450,3))
        self.trial(a)

    def test_ties(self):
        self.trial(np.zeros((50,7),np.int64))

    def test_conflicting(self):
        self.trial([[1,1,1,1,4,0,3],[1,1,1,1,3,1,4],[2,1,2,1,4,0,4],
                    [3,1,3,1,4,0,4],[2,2,2,2,2,2,2],[1,1,1,1,4,0,3]])

    def test_unsorted(self):
        a=np.arange(21,dtype=np.int64).reshape(3,7)
        out=np.empty((3,4),np.int32)
        self.assertNotEqual(self.lib.maxima(a,np.arange(3,dtype=np.int32),3,out),0)


if __name__=='__main__':
    unittest.main()
