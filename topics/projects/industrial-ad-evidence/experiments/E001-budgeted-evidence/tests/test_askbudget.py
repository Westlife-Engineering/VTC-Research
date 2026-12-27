import unittest
from itertools import permutations
import numpy as np

from askbudget.learning import (design,target,fit,cross,outcomes,permutations as shuffles,
                                fixed_null)
from askbudget.opportunity import choose


class TestOneQuestion(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(284)
        self.scores=rng.normal(size=(12,4,4))
        self.text=rng.integers(60,200,size=(12,4))
        self.src=np.repeat(["A","B","C"],4)
        self.tie=np.tile([0,1,2,3],(12,1))
        self.d=dict(low=rng.integers(0,2,(12,4)),high=rng.integers(0,2,(12,4)),
                    flip=rng.integers(0,2,(12,4)))

    def test_input(self):
        x=design(self.scores,self.text)
        np.testing.assert_allclose(x,design(self.scores[:,:,::-1]+4,self.text),atol=1e-12)
        np.testing.assert_allclose(x.sum(1),0,atol=1e-12)

    def test_goals(self):
        sample=dict(low=np.array([[0,1,0,1]]),high=np.array([[1,0,0,1]]),
                    flip=np.array([[1,1,1,0]]))
        np.testing.assert_array_equal(target(sample,"gain"),[[1,-1,0,0]])
        np.testing.assert_array_equal(target(sample,"error"),[[1,0,1,0]])
        np.testing.assert_array_equal(target(sample,"flip"),[[1,1,1,0]])

    def test_leak(self):
        x=design(self.scores,self.text)
        y=target(self.d,"gain").copy()
        a,b=cross(x,y,x,self.src,self.tie)
        mask=self.src=="C"
        x2=x.copy()
        x2[mask]*=100
        y[mask]+=np.arange(4)*200
        c,d=cross(x2,y,x,self.src,self.tie)
        np.testing.assert_array_equal(a[mask],c[mask])
        np.testing.assert_array_equal(b["C"],d["C"])

    def test_ridge(self):
        x=design(self.scores,self.text)
        y=target(self.d,"gain")
        np.testing.assert_allclose(fit(x,y+np.arange(len(y))[:,None]),fit(x,y))
        self.assertTrue(np.isfinite(fit(x*0,y)).all())

    def test_forced(self):
        low=np.array([[1]*4,[0,0,1,1]])
        high=np.array([[0]*4,[1,1,0,1]])
        act=choose(high-low,np.array([[3,2,1,0],[0,1,2,3]]))
        np.testing.assert_array_equal(act,[3,0])
        np.testing.assert_array_equal(outcomes(low,high,act),[[1,1,1,0],[1,0,1,1]])

    def test_counts(self):
        src=self.src
        act=np.arange(12)%3
        for p in shuffles(src,20,37):
            for g in ("A","B","C"):
                idx=src==g
                self.assertEqual(sorted(act[idx]),sorted(act[p][idx]))
        gain=target(self.d,"gain")
        exact=fixed_null(src,act,gain)
        for g in ("A","B","C"):
            ix=np.flatnonzero(src==g)
            avg=np.mean([gain[ix,p].sum() for p in permutations(act[ix])])
            self.assertAlmostEqual(exact[ix].sum(),avg)


class TestLayout(unittest.TestCase):
    def test_links(self):
        from askbudget.overlap import components
        x=components([{"a"},{"b"},{"b","z"},{"unlinked"},{"a","z"}])
        self.assertEqual(x,[0,0,0,3,0])

    def test_contrast(self):
        from askbudget.layout import gap
        z=np.array([-4,-2,0,6])
        self.assertEqual(gap(z,3),8)
        self.assertEqual(gap(z[::-1]+10,0),8)

    def test_geometry(self):
        from askbudget.layout import stats
        x=np.arange(1,197)
        p=dict(hot=[0,1,7,8],coarse=list(range(20,36)))
        np.testing.assert_allclose(stats(x,p),stats(100*x,p))
        np.testing.assert_allclose(stats(x,p)[4:],stats(x[::-1],p)[4:])

    def test_omit(self):
        from askbudget.layout import train,TASKS
        rng=np.random.default_rng(9923)
        x=rng.normal(size=(24,8))
        z=rng.normal(size=(8,8))
        y=rng.normal(size=24)
        t=np.tile(TASKS,6)
        u=np.tile(TASKS,2)
        a=train(x,t,y,z,u,"omit")[0]
        for k in TASKS:
            b=train(x,t,y+99*(t==k),z,u,"omit")[0]
            np.testing.assert_array_equal(a[u==k],b[u==k])
        c=train(x,t,y,z,u,"all")[0]
        for i in range(len(u)):
            d=train(x,t,y,z[i:i+1],u[i:i+1],"all")[0]
            self.assertAlmostEqual(c[i],d[0])

    def test_quota(self):
        from askbudget.layout import half,expected
        score=np.array([1.,1.,5,2,-3,0])
        group=np.array([1,1,2,2,2,2])
        act=half(score,group,np.arange(6)[::-1])
        np.testing.assert_array_equal(act,[False,True,True,True,False,False])
        np.testing.assert_array_equal(expected(group,score>0),[1,1,.5,.5,.5,.5])
