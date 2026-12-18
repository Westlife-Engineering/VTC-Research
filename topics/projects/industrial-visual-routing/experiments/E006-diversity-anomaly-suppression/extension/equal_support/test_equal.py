"""Tiny independent reference laws, tie tests and assignment invariants."""
import itertools as it
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from equal_support import equal_replay as p
from equal_support.quantile import above,cutoff_cdf
from expectation import weighted_auc


class Check(unittest.TestCase):
    def test_ties(self):
        a=np.array([[0.,0.],[0.,1.],[1.,2.],[0.,0.]])
        prob=np.full((4,2,2),.5)
        prob[:,1]=[1.,0.]
        support,mass=cutoff_cdf(a,prob)
        np.testing.assert_array_equal(support,[1.,2.])
        np.testing.assert_allclose(mass,[[.5,1.],[1.,1.]])
        x=above(a,prob,(support,mass))
        np.testing.assert_allclose(x[:,0],[0.,0.,.25,0.])
        self.assertTrue(np.all(x[:,1]==0))

    def test_rank_and_atomics(self):
        for n in [1,2,19,20,21,39,40,120]:
            scores=np.arange(n*3).reshape(n,-1)
            prob=np.broadcast_to(np.eye(3),(n,3,3))
            law=cutoff_cdf(scores,prob)
            cut=np.sort(scores,axis=0)[(95*n+99)//100-1]
            np.testing.assert_allclose(above(scores,prob,law),scores>cut)

    def test_independent_exhaustion(self):
        rng=np.random.default_rng(934)
        for n in (7,20,41):
            a=rng.integers(-1,6,(n,3))
            prob=rng.dirichlet((1,3,2),size=(n,5))
            d=6
            prob[d:]=np.array([0.,1.,0.])
            support,cdf=cutoff_cdf(a,prob)
            gold=np.zeros_like(cdf)
            for ix in it.product(range(3),repeat=d):
                cut=np.sort(np.r_[a[np.arange(d),ix],a[d:,1]])[(95*n+99)//100-1]
                gold[cut<=support]+=np.prod(prob[np.arange(d),:,ix],axis=0)
            np.testing.assert_allclose(gold,cdf,rtol=0.,atol=1.e-12)

    def test_binomial_tail(self):
        import math
        n=144
        data=np.tile([0.,1.],(n,1))
        rates=np.array([0.,.001,.05,.5,1.])
        p=np.broadcast_to(np.column_stack((1.-rates,rates)),(n,len(rates),2))
        support,cdf=cutoff_cdf(data,p)
        expected=sum(math.comb(n,k)*(rates**k)*(1.-rates)**(n-k) for k in range(n//20+1))
        np.testing.assert_allclose(cdf[0],expected,rtol=1.e-12,atol=1.e-15)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            cutoff_cdf(np.ones((2,1)),np.full((2,1,1),.6))
        with self.assertRaises(ValueError):
            cutoff_cdf(np.array([[0.,np.nan]]),np.full((1,1,2),.5))

    def test_sampling(self):
        rng=np.random.default_rng(808)
        utility=rng.integers(0,7,(16,19))/6.
        cost=rng.integers(0,193,(16,19))/192.
        h=p.prev.nuisance(rng.normal(size=(19,19)))
        z=rng.random(len(utility))>.5
        coins=rng.random((len(utility),len(p.SEEDS)))
        prob,info=p.math.distribution(utility,cost,h)
        choice=p.decide(prob,z,coins).reshape(len(z),4,7,4,-1)
        for i in range(len(z)):
            for g,t,j,s in it.product(range(4),range(7),range(4),range(len(p.SEEDS))):
                q=prob[i,g,t,(j%2)^int(j>1 and not z[i])].cumsum()
                ix=np.searchsorted(q/q[-1],coins[i,s],side='right')
                self.assertEqual(choice[i,g,t,j,s],p.COLS[ix])

    def test_analytic_linear_pair_difference(self):
        rng=np.random.default_rng(121)
        a=rng.integers(-2,3,size=(8,19))
        z=rng.random(len(a))>.5
        prob,_=p.math.distribution(rng.random(a.shape),rng.random(a.shape),p.prev.nuisance(a))
        w=p.expand(prob,z).reshape(len(a),-1,19)
        y=np.arange(len(a))<5
        answer=weighted_auc(y,a,w).reshape(4,7,2,2)
        delta=answer[:,:,:,0]-answer[:,:,:,1]
        np.testing.assert_allclose(delta,delta[:,[-1]]*np.asarray(p.DOSES)[None,:,None],atol=1.e-12)
        # Marginal weighting agrees with explicitly enumerating all ordered endpoint pairs.
        num=0.
        for i,j in it.product(np.flatnonzero(y),np.flatnonzero(~y)):
            winning=(1.+np.sign(a[i][:,None]-a[j][None]))/2
            num+=w[i,-1]@winning@w[j,-1]
        self.assertAlmostEqual(num/(y.sum()*(~y).sum()),answer[-1,-1,-1,-1])


if __name__=='__main__':
    unittest.main(verbosity=2)
