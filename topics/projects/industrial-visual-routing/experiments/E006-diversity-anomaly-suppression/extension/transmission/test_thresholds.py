import unittest
import numpy as np
import thresholds as th
from stats_bootstrap6 import product_estimates
import channel as p


class Steps(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(90)

    def test_grids(self):
        z=np.array([0.,0.,1.,.75])
        e=p.events(z,4)
        x=np.tile(np.arange(4),(len(z),1))
        points=th.nodes(e)
        levels=np.vstack([a for _,a in th.batches(e,x,points,size=2)])
        for t in np.r_[points,np.nextafter(points,np.inf),-np.inf]:
            np.testing.assert_array_equal(levels[th.at(points,t)],(e>=t).sum(1))

    def test_cutoff(self):
        for n in (1,19,20,21,42,100):
            z=p.events(self.rng.integers(-3,4,n).astype(float),4)
            x=self.rng.normal(size=(n,4))
            table=th.calibrate(z,x)
            for t,s in table:
                values=sorted(v[int(np.sum(e>=t))] for e,v in zip(z,x))
                self.assertEqual(s,values[int(np.ceil(n*.95))-1])

    def test_tied(self):
        v=np.zeros((1,25))
        m=th.metrics(v,np.zeros(1),np.array([0]*20+[1]*4+[2]))
        np.testing.assert_allclose(m,[[0.,0.,0.,.5,.2,.2]])

    def test_exact_reference(self):
        from stats_bootstrap6 import ArmOrder
        for n in (20,29,77):
            cal=self.rng.integers(0,8,n).astype(float)
            y=self.rng.integers(0,3,n)
            y[:3]=[0,1,2]
            test=self.rng.integers(0,8,(20,n)).astype(float)
            cut=np.sort(cal)[(95*n+99)//100-1]
            rows=th.metrics(test,np.full(len(test),cut),y)
            for row,s in zip(rows,test):
                x=ArmOrder.from_scores(cal,s,y)
                w=np.ones((1,n),dtype=np.int32)
                q,c,a,b=x.estimates(w,w,np.array([(y==0).sum()]),np.array([(y>0).sum()]))
                np.testing.assert_allclose(row,[*c[0,:3],a[0],b[0],c[0,3]],rtol=1.e-13,atol=1.e-13)

    def test_calibration_events(self):
        c=np.array([[.5,1.],[2.,6.],[np.inf,3.]])
        e=np.array([[1.],[0.]])
        s=np.array([[0.,5.],[4.,4.]])
        result=th.test(e,s,np.array([0,1]),c)
        np.testing.assert_array_equal(result[:,0],[0.,.5,1.,2.,np.inf])
        np.testing.assert_array_equal(result[:,1],[1.,1.,0.,0.,1.])
        np.testing.assert_array_equal(result[:,2],[1.,1.,0.,0.,0.])

    def test_aggregate(self):
        a=np.asarray([[0.,1.,2.,4.,.6,.6,1.],[np.inf,0.,1.,2.,.8,.3,0.]])
        b=np.asarray([[-1.,1.,0.,2.,.7,.7,1.],[np.inf,1.,0.,1.,.6,.4,.5]])
        q=th.pool([a,b],3)
        np.testing.assert_allclose(q[1],[0.,2.,2.,5.,.6,.5,.5])

    def test_union(self):
        x=np.asarray([-3.,-2.,0.,4.,np.inf])
        q=list(th.ranges(x,np.array([True,True,False,True,True])))
        self.assertEqual(q,[(-np.inf,-2.,0,1),(0.,np.inf,3,4)])


if __name__=='__main__':
    unittest.main()
