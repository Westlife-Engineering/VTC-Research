import unittest
import numpy as np
import utilities as u


class Geometry(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(777)
        self.n=4
        self.a=rng.random((self.n,576),dtype=np.float32)
        z=rng.integers(0,50,size=self.a.shape)
        self.order=np.argsort(z,axis=1,kind='stable')
        self.top=np.argsort(-z,axis=1,kind='stable')
        self.e=np.where(u.VALID,rng.random((self.n,576,8),dtype=np.float32)*2-1,0.)
        self.select=np.argsort(rng.random((4,20,576)),axis=2)[:,:,:192]
        self.x=u.grid(self.a,self.order,self.e,self.select,self.top)

    def test_constants(self):
        self.assertEqual(len(u.OPS),59)
        self.assertEqual(self.x.shape,(4,59,20))
        self.assertTrue((self.x[:,0,:]<=1).all())

    def test_directed(self):
        for i in range(4):
            for j in (0,4,12,19):
                keep=self.select[i,j]
                mask=np.isin(np.arange(576),keep)
                cover=np.zeros(576)
                penalty=0.
                for s in keep:
                    for p,t in enumerate(u.NEIGHBOR[s]):
                        if t!=576:
                            w=max(0.,float(self.e[i,s,p]))
                            if mask[t]:
                                penalty+=w
                            cover[t]=max(cover[t],w*float(self.a[i,s]))
                div=1.-penalty/(8*192)
                self.assertAlmostEqual(self.x[i,0,j],div,12)
                for key in ('base','three'):
                    a=self.a[i].astype(np.float64)
                    if key=='three':
                        a[self.order[i]]=np.sort(a)
                    for b in u.LEVEL:
                        mass=a[mask].sum()+np.minimum(a[~mask],b*cover[~mask]).sum()
                        self.assertAlmostEqual(self.x[i,u.OPS.index(u.KEY[key,b,4.]),j],
                                        div+4.*mass/a.sum(),12)

    def test_top(self):
        for k in (1,12,24,192):
            idx=u.OPS.index(u.KEY['top',0.,k])
            for i in range(4):
                mask=np.isin(self.top[i,:k],self.select[i,0])
                self.assertEqual(self.x[i,idx,0],mask.mean())

    def test_order_invariance(self):
        actual=u.grid(self.a,self.order,self.e,self.select[:,:,::-1],self.top)
        np.testing.assert_array_equal(actual,self.x)

    def test_incomplete(self):
        self.select[0,4,3]=self.select[0,4,5]
        with self.assertRaises(Exception):
            u.grid(self.a,self.order,self.e,self.select,self.top)


if __name__=='__main__':
    unittest.main()
