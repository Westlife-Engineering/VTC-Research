import unittest
import numpy as np
import oc_metrics as m
import oc_rank as r


class Curves(unittest.TestCase):
    def setUp(self):
        n,d=r.axis([10],m.POINTS)
        self.x=n/d

    def test_triangle(self):
        x=self.x
        z=np.stack((x,x),axis=-1)
        out=m.readout(x,z)
        np.testing.assert_allclose(out[:6],[a/b for a,b in m.POINTS])
        np.testing.assert_allclose(out[6:],[(a+b)/2 for a,b in m.WINDOWS])
        gap,pct=m.measure(x,z-.055)
        self.assertAlmostEqual(gap[0],-.045)
        self.assertAlmostEqual(pct[0],.5,places=10)
        self.assertEqual(pct[1],0.)

    def test_edge(self):
        y=np.ones((len(self.x),2))
        y[m.locate(self.x,.1),1]=-2.
        gap,pct=m.measure(self.x,y)
        self.assertEqual(gap[0],-2)
        self.assertAlmostEqual(pct[0],1.)
        self.assertEqual(m.readout(self.x,y)[4],-2.)

    def test_area(self):
        rng=np.random.default_rng(1413)
        x=rng.integers(0,9,(180,23))
        truth=rng.integers(0,3,23)
        n,d=r.axis([(truth==0).sum()],m.POINTS)
        c=r.evaluate(x,truth,n,d)
        ref=(.5+.5*np.sign(x[:,truth==1,None]-x[:,None,truth==0])).mean(-1).sum(-1)
        np.testing.assert_allclose(m.micro_pairs(x,truth),ref,rtol=0,atol=1e-13)
        np.testing.assert_allclose(m.readout(n/d,c)[:,-1],ref,rtol=0,atol=1e-13)

    def test_drop(self):
        count=np.array([10,15,1,1])
        value=np.array([[9.,2.],[10.,3.],[1.,0.],[0.,1.]])
        v,j=m.deletion(value,count,1)
        self.assertAlmostEqual(v[0],11/17)
        self.assertEqual(tuple(j[:,0]),(0,3))
        v,j=m.deletion(value,count,2)
        self.assertAlmostEqual(v[0],.5)
        self.assertEqual(tuple(j[0]),(0,1))


if __name__=='__main__':
    unittest.main()
