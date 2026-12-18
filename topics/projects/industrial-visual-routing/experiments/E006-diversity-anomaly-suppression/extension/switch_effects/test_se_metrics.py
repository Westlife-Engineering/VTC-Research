import unittest
import numpy as np
import se_metrics as m
from se_compute import metrics


class CheckEffects(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(715)
        self.cal=np.round(self.rng.normal(size=(3,20)),1)
        self.x=np.round(self.rng.normal(size=(3,13)),1)
        self.y=np.array([0,1,2,0,2,1,0,0,1,2,0,1,0])
        self.c=np.arange(20)%2==0
        self.t=np.arange(13)%4<2

    def detail(self):
        return m.detail(self.cal,self.x,self.y,self.c,self.t,[.5,-.25],metrics)

    def test_cuts_and_corners(self):
        a=self.detail()
        cut=np.sort(np.where(self.c,*self.cal[[1,0]]))[-2]
        self.assertEqual(a['cut'][0,2],cut)
        self.assertEqual(a['cut'][0,11],cut)
        self.assertEqual(a['cut'][0,10],a['cut'][0,0])
        v=a['observed']
        e=m.calibration_effect(v)
        np.testing.assert_allclose(e[:,:2].sum(1),v[:,2]-v[:,0],atol=1.e-14)
        np.testing.assert_array_equal(e[:,0,3:],np.zeros((2,3)))

    def test_alarms(self):
        a=self.detail()
        x=np.where(self.t,self.x[1],self.x[0])
        on=x>a['cut'][0,2]
        for ii,k in enumerate((0,3)):
            prev=self.x[2*ii]>a['cut'][0,k]
            for i in range(2):
                for j in range(3):
                    ok=(self.t==i)&(self.y==j)
                    want=[sum(ok&u&v)for v in (~prev,prev)for u in (~on,on)]
                    np.testing.assert_array_equal(a['alarms'][0,2,ii,i,j],want)

    def test_static_gate(self):
        self.t[:]=False
        self.c[:]=False
        a=self.detail()
        self.assertTrue(np.isnan(a['within'][:,1]).all())
        np.testing.assert_array_equal(a['observed'][:,0],a['observed'][:,2])
        self.assertEqual(a['pair'][0,0,0].sum(),42)
        self.assertTrue((a['pair'][0,0,0]==np.diag(np.diag(a['pair'][0,0,0]))).all())

    def test_pairwise(self):
        a=self.detail()
        w=np.where(self.t,self.x[1],self.x[0])
        tab=np.zeros_like(a['pair'][0])
        for i in np.flatnonzero(self.y):
            for j in np.flatnonzero(self.y==0):
                v=[int(np.sign(x[i]-x[j]))+1 for x in (self.x[0],w)]
                tab[int(self.t[i]),int(self.t[j]),v[0],v[1]]+=1
        np.testing.assert_array_equal(tab,a['pair'][0])

    def test_branch_and_position(self):
        a=m.columns(self.x,self.t,[.5,-.125],False)
        np.testing.assert_allclose(a[4]+a[5],a[0]+a[2],atol=1.e-14)
        np.testing.assert_allclose(a[7]+a[8],a[0]+a[2],atol=1.e-14)
        np.testing.assert_allclose(a[6]-a[3],self.t*.5,atol=1.e-14)
        np.testing.assert_allclose(a[9]-a[3],-.125*self.t,atol=1.e-14)
        np.testing.assert_allclose(a[10],a[2])

    def test_pool(self):
        x=np.array([3.,4.,5.,1.,.8,1.5])
        np.testing.assert_array_equal(m.pool(x,2,3),[3.,4.,5.,.5,.4,.5])
        np.testing.assert_array_equal(x,[3.,4.,5.,1.,.8,1.5])


if __name__=='__main__':
    unittest.main()
