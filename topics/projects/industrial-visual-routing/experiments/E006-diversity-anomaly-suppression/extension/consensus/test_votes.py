"""Controls for decision timing, ordinal coding and paired statistics."""
import unittest
from itertools import product

import numpy as np

import votes as p
import vote_assess as v


class Votes(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(501)
        self.y=rng.normal(size=(12,20))
        self.z=rng.normal(size=(10,4))

    def test_all_patterns(self):
        z=np.asarray(list(product([-1.,0.],repeat=4)))
        rec=p.levels(z,np.array([0.]))
        for i,row in enumerate(z):
            n=int((row>=0).sum())
            for j in range(4):
                pivot=0 if row[j]<0 else (1 if n<3 else n-1)
                self.assertEqual(rec[p.PIVOT[j],4][i,0],pivot)
                self.assertEqual(rec[p.MERGED[j],4][i,0],n-int(n>j))

    def test_order(self):
        for lev in p.levels(self.z,np.array(p.T)).values():
            self.assertTrue((np.diff(lev,axis=1)<=0).all())
            self.assertTrue((lev[:,-1]==0).all())

    def test_permutation(self):
        x=p.levels(self.z,np.array(p.T))
        order=[2,3,0,1]
        y=p.levels(self.z[:,order],np.array(p.T))
        for s in p.POOLED+p.MERGED:
            np.testing.assert_equal(x[s,4],y[s,4])
        for j in range(4):
            np.testing.assert_equal(x[p.PIVOT[order[j]],4],y[p.PIVOT[j],4])

    def test_ties(self):
        z=np.ones((4,4))
        for s in p.SIGNALS+p.POOLED:
            np.testing.assert_equal(p.levels(z,np.array([.25,1.,1.75,2.]))[s,4][0],[3,2,1,0])
        z[1,0]=np.nan
        with self.assertRaises(ValueError):
            p.levels(z,np.array([0.]))

    def test_replay(self):
        parent=np.zeros((10,len(p.m.PATHS)))
        parent[:,[p.m.PATHS.index(s) for s in p.SIGNALS]]=self.z
        old=p.HOST[:10]
        picks,offsets=p.route(self.z,self.y,old)
        earlier=p.prior.route(parent,self.y,old)
        for x,y in zip((picks,offsets),earlier):
            np.testing.assert_equal(x[:,v.study.WITNESS],y[:,v.study.PREVIOUS])
        self.assertEqual(picks.shape,(10,1321))
        source=np.arange(10*len(p.ALL),dtype=float).reshape(10,-1)
        answer=p.gather(source,picks,offsets)
        np.testing.assert_equal(answer[:,len(p.ALL):len(p.ALL)+1321],np.take_along_axis(source,picks,1))
        np.testing.assert_equal(answer[:,p.ARMS.index(p.P3)],np.diag(source[:,old]))

    def test_agreement_order(self):
        for z in (np.full_like(self.z,-1.e6),np.full_like(self.z,1.e6)):
            routed,_=p.decisions(z,self.y)
            for k in p.L4:
                idx=[j for j,arm in enumerate(p.PATHS[1:]) if p.DESIGN[arm]['mode']==k]
                self.assertTrue((routed[:,idx]==routed[0,idx[0]]).all())

    def test_state(self):
        y=np.array([1,1,0,0,1,0,1],bool)
        k=np.array([1,3,2,1,1,0,1])
        hist,pi,r=v.state(k,y,4)
        self.assertAlmostEqual(pi.sum(),1.)
        np.testing.assert_equal(hist,[[1,1,1,0],[0,3,0,1]])
        self.assertAlmostEqual(r['score_auc'],np.mean([.5+.5*np.sign(i-j) for i,j in product(k[y],k[~y])]))
        self.assertAlmostEqual(r['score_ap'],.25+.75*4/6)
        _,_,tie=v.state(k*0,y,2)
        self.assertEqual(tie['score_auc'],.5)
        self.assertAlmostEqual(tie['score_ap'],4/7)

    def test_families(self):
        for name,values in v.families().items():
            self.assertEqual(len(values),len(set(values)),name)
            labels=set(p.ARMS)
            self.assertTrue(all(a!=b and a in labels and b in labels for a,b in values))
        for terms in v.contrasts().values():
            self.assertEqual(len(terms),24)
            for _,weights in terms:
                self.assertAlmostEqual(sum(w for a,w in weights),0.)


if __name__=='__main__':
    unittest.main()
