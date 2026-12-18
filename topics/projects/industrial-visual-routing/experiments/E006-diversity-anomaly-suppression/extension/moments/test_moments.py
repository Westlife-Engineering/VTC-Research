import itertools
import unittest

import numpy as np
from common6 import ALL
import projected as p
import expectation as e
import assess_moments as s


class ConditionalBalance(unittest.TestCase):
    def setUp(self):
        gen=np.random.default_rng(579)
        self.y=gen.standard_normal((32,20))-.3*np.arange(20)
        self.u=gen.uniform(size=(6,59,19))
        self.h=p.nuisance(self.y[:,p.KEEP])
        self.ids=[f'{v:064x}' for v in range(6)]
        self.coins=p.coins(self.ids)

    def test_rank_deficiency(self):
        h=p.nuisance(np.ones((12,19)))
        q,m=p.basis(h,'cdf')
        self.assertEqual(q.shape,(19,1))
        prob=p.distribution(self.u,q,m)
        self.assertTrue(np.isfinite(prob).all())
        np.testing.assert_allclose(prob.sum(3),1.)

    def test_no_remaining_degree(self):
        for g in p.GROUP:
            q,m=p.basis(self.h,g)
            u=m.T[None]
            prob=p.distribution(u,q,m)
            np.testing.assert_allclose(prob,1./19)

    def test_wins_and_moments(self):
        for g in p.GROUP:
            q,m=p.basis(self.h,g)
            prob=p.distribution(self.u,q,m)
            signs=prob[:,:,0]-prob[:,:,1]
            np.testing.assert_allclose(signs@m,0,atol=1.e-11)
            self.assertTrue((np.sum(signs*self.u,axis=-1)>0).all())
            self.assertTrue((np.prod(prob,axis=2)==0).all())
            if g=='moments':
                moments=(self.y[:,p.KEEP]**2).mean(0)
                np.testing.assert_allclose(signs@moments,0.,atol=1.e-11)

    def test_quantiles_use_reference_only(self):
        y=self.y[:,p.KEEP]
        for j in range(p.N):
            for i,t in enumerate(p.LEVELS):
                threshold=np.quantile(y,t)
                self.assertEqual(self.h[j,4+i],float((y[:,j]<=threshold).mean()))

    def test_seeds_and_cdf_tail(self):
        np.testing.assert_array_equal(p.coins(self.ids[::-1])[::-1],self.coins)
        probs=np.zeros((1,1,2,19))
        probs[0,0,0,0]=1.
        probs[0,0,1,-1]=1.
        r=p.sample(probs,np.array([[0.,np.nextafter(1.,0.)]]))
        np.testing.assert_array_equal(r[0,0,0],p.COLS[0])
        np.testing.assert_array_equal(r[0,0,1],p.COLS[-1])

    def test_route_and_projection_independence(self):
        high=np.arange(6)>2
        a,b=p.route(self.u,high,self.coins,self.y)
        i,j=p.route(self.u[2:3],high[2:3],self.coins[2:3],self.y)
        np.testing.assert_array_equal(i,a[2:3])
        np.testing.assert_allclose(j,b[2:3],atol=1.e-12,rtol=0)
        self.assertFalse((a==ALL.index('AP192')).any())
        wt=e.probability(b,high)
        np.testing.assert_array_equal(a,p.sample(wt,self.coins).reshape(6,-1))
        for k,(g,u,switch) in enumerate(p.PAIRS):
            name=p.arm(g,u,True,switch)
            self.assertEqual(name,p.PATHS[1+10*k])
            if switch:
                z=p.PAIRS.index((g,u,False))
                np.testing.assert_array_equal(wt[high,k],wt[high,z])
                np.testing.assert_array_equal(wt[~high,k],wt[~high,z,::-1])

    def test_gather(self):
        answer=np.tile(np.arange(len(ALL),dtype=float),(2,1))
        chosen=np.full((2,len(p.PATHS)),p.COLS[0])
        shift=np.arange(2)[:,None]*np.ones_like(chosen)
        x=p.gather(answer,chosen,shift)
        np.testing.assert_array_equal(x[:,p.ARMS.index(p.REM[1])],[p.COLS[0],p.COLS[0]-1])
        np.testing.assert_array_equal(x[:,p.ARMS.index(p.ONLY[2])],[p.HOST[p.ANCHOR],p.HOST[p.ANCHOR]+1])

    def test_analytic_auc_ties(self):
        scores=np.array([[.5,.8,.5],[.7,.3,.2],[.7,.8,.1],[.2,.3,.2],[.5,.5,.5]])
        gen=np.random.default_rng(32)
        prob=gen.dirichlet([1.,1.,1.],size=(5,91))
        label=np.array([True,False,False,True,False])
        expected=np.zeros(91)
        for i,j in itertools.product(np.flatnonzero(label),np.flatnonzero(~label)):
            for a,b in itertools.product(range(3),repeat=2):
                h=float(scores[i,a]>scores[j,b])+.5*(scores[i,a]==scores[j,b])
                expected+=prob[i,:,a]*prob[j,:,b]*h/6
        np.testing.assert_allclose(e.weighted_auc(label,scores,prob),expected,atol=1.e-13,rtol=0)
        np.testing.assert_allclose(e.weighted_auc(label,np.ones_like(scores),prob),.5,atol=1.e-13)

    def test_families_and_contrasts(self):
        names=set(p.ARMS)
        for k,items in s.families().items():
            self.assertEqual(len(items),1260 if k=='opposed' else 2520)
            for a,b in items:
                self.assertTrue(a in names and b in names and a!=b)
        for rows in s.contrasts().values():
            self.assertEqual(len({v[0] for v in rows}),len(rows))
            for k,weights in rows:
                self.assertIn(k,names)
                self.assertTrue(all(a in names for a,_ in weights))
                self.assertAlmostEqual(sum(w for _,w in weights),0.)

    def test_balanced_diagnostics(self):
        wt=e.probability(p.route(self.u,np.arange(6)<3,self.coins,self.y)[1],np.arange(6)<3)
        audit=e.balance(wt,self.h,self.y[:,p.KEEP],self.u[:,e.U])
        self.assertTrue(np.max(audit['cdf_error'][:,e.G==3])<1.e-11)
        self.assertTrue(np.min(audit['full_cdf_error'])>=0)


if __name__=='__main__':
    unittest.main()
