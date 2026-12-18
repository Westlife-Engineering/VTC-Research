import itertools
import math
import unittest
import numpy as np
import exact as e


def candidates(high,eligible):
    for ids in itertools.combinations(np.flatnonzero(eligible),int(high[eligible].sum())):
        v=high.copy()
        v[eligible]=False
        v[list(ids)]=True
        yield v


def empirical(x,high,eligible):
    n=len(x)
    return np.array([np.sort(x[np.arange(n),idx.astype(int)])[(95*n+99)//100-1]
                     for idx in candidates(high,eligible)])


class TestBinary(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(17)

    def test_general_probability(self):
        for n in range(1,8):
            for p in range(n+1):
                for q in range(n-p+1):
                    for h in range(n+1):
                        v=[sum(i<p for i in ids)+q-sum(p<=i<p+q for i in ids)
                           for ids in itertools.combinations(range(n),h)]
                        for u in range(-1,n+1):
                            self.assertAlmostEqual(e.probability(n,h,p,q,u),sum(x<=u for x in v)/len(v))

    def test_with_pinned(self):
        for n in (7,19,20,21,40,42):
            data=self.rng.integers(0,10,(n,2)).astype(float)
            high=self.rng.random(n)>.6
            eligible=np.arange(n)<6
            law=e.cut_law(data,high,eligible)
            cuts=empirical(data,high,eligible)
            for x in np.linspace(0.,10.,41):
                self.assertAlmostEqual(e.alarm(law,x),np.mean(cuts<x))

    def test_no_moves(self):
        data=self.rng.normal(size=(40,2))
        high=self.rng.random(len(data))>.45
        fixed=np.zeros(len(high),bool)
        law=e.cut_law(data,high,fixed)
        np.testing.assert_array_equal(law,np.array([[empirical(data,high,fixed)[0],1.]]))

    def test_ties(self):
        a=np.ones((9,2))
        np.testing.assert_array_equal(e.cut_law(a,np.ones(9,bool),np.ones(9,bool)),[[1.,1.]])
        self.assertEqual(e.alarm(np.array([[1.,1.]]),1.),0.)

    def test_large_integer(self):
        n=1668
        self.assertTrue(math.comb(n,800)>2**1024)
        p=e.probability(n,800,80,84,82)
        self.assertTrue(.25<p<.75)

    def test_complete_joint(self):
        cal=self.rng.integers(-4,5,size=(21,2)).astype(float)
        test=self.rng.integers(-4,5,size=(7,2)).astype(float)
        y=np.array([0,1,0,2,1,2,0])
        selected=self.rng.random(21)>.5
        free=np.arange(21)<5
        cuts=empirical(cal,selected,free)
        law=e.cut_law(cal,selected,free)
        for h in range(8):
            results=[]
            for sel in candidates(np.arange(7)<h,np.ones(7,bool)):
                v=test[np.arange(7),sel.astype(int)]
                a=np.mean([.5+.5*np.sign(i-j) for i in v[y>0] for j in v[y==0]])
                for c in cuts:
                    results.append([np.sum((v>c)&mask) for mask in (y==1,y==0,y>0)]+[a])
            np.testing.assert_allclose(e.expectation(law,test,y,h),np.mean(results,axis=0),atol=1.e-14)

    def test_all_shifts(self):
        y=self.rng.normal(size=(18,6))
        a=self.rng.random(len(y))>.5
        s=e.shifts(y,y.mean(0),np.array([1,3]),2,a)
        self.assertTrue(all(v.shape==(len(a),2) for v in s))
        ix=np.arange(len(y)),a.astype(int)
        np.testing.assert_array_equal(s[0][ix],s[-1][ix])
        np.testing.assert_allclose(s[2][ix]-s[0][ix],y[:,2]-s[1][ix])

    def test_fixed(self):
        test=np.array([[1.,0.],[1.,10.],[0.,2.]])
        y=np.array([1,2,0])
        ans=e.fixed(np.array([0.,4.]),test,y)
        np.testing.assert_array_equal(ans,np.array([[1.,0.,2.,1.],[0.,0.,1.,.5]]))


if __name__=='__main__':
    unittest.main()
