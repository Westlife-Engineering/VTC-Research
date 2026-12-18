"""Regression and adversarial checks for P20."""
import unittest
import numpy as np
from common6 import ALL

import width_assess as a
from width_assess import p,diag


class TestSplit(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(46)
        self.x=r.normal(1,3,(9,len(p.m.PATHS)))
        self.y=r.normal(0,.7,(12,len(p.FORMULA)))
        self.y+=np.linspace(-2,2,self.y.shape[1])

    def test_design(self):
        self.assertEqual((len(p.CHECKS),len(p.PATHS),a.DEV),(46,2352,'SW0650'))
        self.assertEqual(len(set(p.ORIGINS)),12)
        self.assertTrue(set(diag.CONTROLS)<set(ALL))

    def test_exact_diagonal(self):
        u,v=p.route(self.x,self.y)
        src={k:p.base.DESIGN[k] for k in p.CHECKS.values()}
        expected=p.base.route(self.x,self.y,src)
        cols=[p.PATHS.index(k) for k in p.CHECKS]
        for matrix,target in zip((u,v),expected,strict=True):
            np.testing.assert_array_equal(matrix[:,cols],target)

    def test_exact_threshold(self):
        z=np.array([0.,1.,2.])
        np.testing.assert_array_equal(p.width_fraction(z,1.,0.),[0.,1.,1.])
        np.testing.assert_array_equal(p.width_fraction(z,1.,2.),[0.,.5,1.])
        np.testing.assert_array_equal(p.width_fraction(z,1.,'flat'),[.5]*3)
        self.x[:,p.m.PATHS.index('MS0740')]=1.
        u,_=p.route(self.x,self.y)
        endpoints=p.panel(np.ones(len(self.x)),1.,self.y.mean(0)-.25*self.y.std(0))
        j=p.PATHS.index(p.SEEN[3,'flat',0.])
        np.testing.assert_array_equal(u[:,j],p.HOST[endpoints[:,0]])

    def test_tied_host(self):
        u,v=p.route(self.x,np.ones_like(self.y))
        self.assertTrue((u==p.HOST[0]).all())
        self.assertFalse(v.any())

    def test_reject_short_or_corrupt(self):
        with self.assertRaises(ValueError):
            p.route(self.x,self.y[:-1])
        self.x[0,0]=np.nan
        with self.assertRaises(ValueError):
            p.route(self.x,self.y)

    def test_gather(self):
        u,v=p.route(self.x,self.y)
        old=np.arange(len(self.x)*len(ALL),dtype=float).reshape(len(self.x),-1)
        x=p.gather(old,u,v)
        self.assertEqual(x.shape,(9,len(p.ARMS)))
        for id in (a.DEV,p.P3,p.PATHS[-1]):
            j=p.PATHS.index(id)
            y=old[np.arange(len(u)),u[:,j]]
            for name,s in [(id,y),('ONLY_'+id,old[:,ALL.index('AP192')]+v[:,j]),('REM_'+id,y-v[:,j])]:
                np.testing.assert_array_equal(x[:,p.ARMS.index(name)],s)
        u[0,0]=-1
        with self.assertRaises(ValueError):
            p.gather(old,u,v)

    def test_ties(self):
        y=np.array([1,0,1,0],bool)
        z=np.array([[3.,1.],[3.,1.],[2.,1.],[0.,1.]])
        high=np.array([0,1,1,0],bool)
        low,hi=diag.ap_parts(y,z,high)
        np.testing.assert_allclose(low,[.25,.25])
        np.testing.assert_allclose(hi,[1/3,.25])
        low,hi=diag.ap_parts(y,z,high,True)
        np.testing.assert_allclose(low,[1/3,.25])
        np.testing.assert_allclose(hi,[.25,.25])
        for invert in (True,False):
            b=np.full(len(y),invert)
            lo,h=diag.ap_parts(y,z,b,True)
            np.testing.assert_allclose(lo+h,[7/12,.5])

    def test_assignment_accounting(self):
        u,_=p.route(self.x,self.y)
        high=np.arange(len(u))>=3
        panel=u[:,:p.SIZE].copy()
        panel[:3]=panel[:3].reshape(3,14,14)[:,:,:1].repeat(14,axis=2).reshape(3,-1)
        panel[3:]=panel[3:].reshape(6,14,14)[:,:1,:].repeat(14,axis=1).reshape(6,-1)
        def rows():
            return list(diag.occupancy('d','cat',0,panel,high,high,high,panel))
        self.assertEqual([r['images'] for r in rows()],[3]*14+[6]*14)
        panel[0,1]=-1
        with self.assertRaises(ValueError):
            rows()

    def test_limits(self):
        x=np.random.default_rng(7).normal(size=(6,len(p.ARMS)))
        x[1,0]=np.nan
        r=list(diag.radii('d',dict(ap=x)))
        centers=x[1:,len(ALL):len(ALL)+len(p.PATHS)]-x[0,len(ALL):len(ALL)+len(p.PATHS)]
        ref=x[:,[p.ARMS.index(id) for id in diag.CONTROLS]]
        err=centers[:,:,None]-(ref[1:]-ref[0])[:,None,:]
        size=abs(err).max(axis=(1,2))
        self.assertAlmostEqual(r[0]['radius'],np.quantile(size[np.isfinite(size)],.95))
        self.assertEqual(len(r),13)

    def test_pairing(self):
        ids=set(p.ARMS)
        for pairs in a.families().values():
            self.assertEqual(len(set(pairs)),len(pairs))
            self.assertTrue(all(u!=v and u in ids and v in ids for u,v in pairs))
        for rows in a.contrasts().values():
            self.assertEqual(len(rows),48)
            self.assertTrue(all(sum(x[1] for x in terms)==0. for _,terms in rows))


if __name__=='__main__':
    unittest.main()
