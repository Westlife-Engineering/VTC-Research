"""Numerical controls for P9, no GPU access."""
import math
import unittest
import numpy as np
import shape as m


class TestShape(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(73)
        self.data=rng.random((18,4,576))
        self.train,self.test=self.data[:12],self.data[12:]

    def test_inventory(self):
        self.assertEqual(len(m.PATHS),1413)
        for k in m.SIDE[1:-1]:
            self.assertIn(('tail','three',k*k,1),m.INDEX)
        self.assertEqual(len(m.FOCUS),8)
        self.assertEqual(len(m.WITNESS),48)
        self.assertEqual(m.WITNESS[m.PREV],'DET_cell_three_3_0')

    def test_position(self):
        x=self.test[:,3]
        a=m.summed(x)
        for w in m.SIDE:
            target=np.lib.stride_tricks.sliding_window_view(x.reshape(-1,24,24),(w,w),axis=(1,2))
            np.testing.assert_allclose(m.boxes(a,w),target.sum((-2,-1)),atol=2.e-12,rtol=0.)
        z=x>.56
        a=m.summed(z)
        for w in (1,3,12,24):
            target=np.lib.stride_tricks.sliding_window_view(z.reshape(-1,24,24),(w,w),axis=(1,2))
            np.testing.assert_array_equal(m.boxes(a,w),target.sum((-2,-1)))

    def test_surprise(self):
        for p in m.TAIL:
            for k in (1,9,36):
                prob=np.array([math.comb(k,i)*p**i*(1.-p)**(k-i) for i in range(k+1)])
                np.testing.assert_allclose(m.surprise(k,p),-np.log(np.cumsum(prob[::-1])[::-1]),
                                           atol=2.e-13,rtol=0.)
            a=m.surprise(576,p)
            self.assertTrue((np.diff(a)>=0.).all() and np.isfinite(a).all() and a[0]==0.<a[1])
            self.assertAlmostEqual(a[-1],-576*math.log(p),places=10)

    def test_corner(self):
        x=np.zeros((13,576))
        x[12,0]=1.
        x[11,30]=1.
        d,phi=m.shape(x,12)
        self.assertTrue(np.isfinite(d).all())
        self.assertAlmostEqual(phi[12,2],2/576.)
        self.assertAlmostEqual(phi[11,2],4/576.)
        self.assertEqual(phi[12,1],.2)

    def test_degenerate(self):
        v=m.signals(np.ones_like(self.test),np.ones_like(self.train))
        self.assertTrue(np.isfinite(v).all())
        self.assertEqual(np.ptp(v,axis=0).max(),0.)
        self.assertEqual(np.abs(m.robust(v,12)).max(),0.)

    def test_anchors(self):
        x=m.signals(self.test,self.train)
        r=m.risk.signals(self.test,self.train)
        for a,b in m.WITNESS.items():
            np.testing.assert_array_equal(x[:,m.PATHS.index(a)],r[b[4:]])

    def test_no_batch_fitting(self):
        x=m.signals(self.test,self.train)
        other=self.test[[0,3,5]].copy()
        other[1]=1.e5
        v=m.signals(other,self.train)
        np.testing.assert_array_equal(x[:13],v[:13])
        np.testing.assert_array_equal(x[-1],v[-1])
        np.testing.assert_array_equal(m.robust(x,12)[-1],m.robust(v,12)[-1])

    def test_shape_translation(self):
        x=self.data[:,0]
        d,p=m.shape(x,12)
        side,_=m.shape(x+4.,12)
        np.testing.assert_allclose(d,side,rtol=0.,atol=1.e-11)
        self.assertTrue(np.all(p[:,1]>=x.mean(1)))

    def test_bounded(self):
        x,y=self.train[:,0],self.train[:,2]
        for t in m.GATE:
            for a in m.WEIGHT:
                v=m.blend(x,y,a,t)
                self.assertTrue((v>=np.minimum(x,y)).all() and (v<=np.maximum(x,y)).all())
        v=np.column_stack([self.train[:,i].max(1) for i in range(4)])
        f=np.column_stack([m.fused(v,t) for t in m.TEMP])
        self.assertTrue((np.diff(f,axis=1)<=1.e-12).all())
        np.testing.assert_array_equal(f[:,0],v.max(1))
        np.testing.assert_array_equal(f[:,-1],v.mean(1))


if __name__=='__main__':
    unittest.main()
