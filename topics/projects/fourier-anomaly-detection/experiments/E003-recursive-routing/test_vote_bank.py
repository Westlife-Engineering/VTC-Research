"""D74 small explicit row-selection, kNN and residual checks, CPU only."""
import itertools
import unittest

import numpy as np
import torch
import direction_bank as db
from test_direction_bank import synthetic
import vote_bank as vb


class TestVote(unittest.TestCase):
    def test_optimum_both(self):
        votes=np.array([5,5,1,6,1,3,0,2,2,1,0,0])
        chosen=vb.choose(votes,list("abc"),4,6)
        self.assertEqual(list(chosen),list(vb.METHODS))
        candidates=[list(c) for c in itertools.combinations(range(12),6)]
        for k,rows in chosen.items():
            np.testing.assert_array_equal(rows,vb.choose(votes,list("abc"),4,6)[k])
            self.assertEqual(len(np.unique(rows)),6)
            self.assertTrue(np.all(rows[1:]>rows[:-1]))
            if k.startswith("vote"):
                vb.boundary(votes,rows,3,4,k)
                feasible=candidates if k=="vote" else [c for c in candidates if all(np.bincount(np.asarray(c)//4,minlength=3)==2)]
                self.assertEqual(votes[rows].sum(),max(votes[c].sum() for c in feasible))
        self.assertEqual(chosen["vote"].tolist(),[0,1,3,5,7,8])
        self.assertEqual(chosen["vote_quota"].tolist(),[0,3,5,7,8,9])

    def test_kth_ties(self):
        d=np.random.default_rng(515).integers(0,6,size=(50,40)).astype(np.float32)
        d[0]=np.float32(0)
        d[:,7:12]=np.inf
        ids,n=vb.nearest(d)
        expect=np.argsort(d,axis=1,kind="stable")
        np.testing.assert_array_equal(ids,expect[:,:10])
        a=np.take_along_axis(d,expect,axis=1)
        self.assertEqual(n,np.count_nonzero(a[:,9]==a[:,10]))
        d[1,:]=np.inf
        with self.assertRaises(ValueError):
            vb.nearest(d)

    def test_arbitrary_rows(self):
        n,c=6,16
        g=db.Geometry(synthetic(n,c,13),c)
        d=db._dist(g.g)
        d[g.q[:,None]//c==g.q[None,:]//c]=np.inf
        full=g.lists[:,:10]
        np.testing.assert_array_equal(np.argsort(d,axis=1,kind="stable")[:,:10],full)
        votes=np.bincount(full.ravel(),minlength=len(d))
        y,bad=vb.direct(g,full)
        self.assertEqual(bad,0)
        for method,pos in vb.choose(votes,list("abcdef"),c,48).items():
            sub=d.copy()
            sub[:,~np.isin(g.q,pos)]=np.inf
            expect=np.argsort(sub,axis=1,kind="stable")[:,:10]
            ids,_=vb.lookup(g,pos,block=7)
            np.testing.assert_array_equal(expect,ids)
            z=db._direction(g.x,g.q,expect)
            err=1.-(z*db._direction(g.x,g.q,full)).sum(1)
            diag=vb.measure(g,pos,votes,y)
            self.assertAlmostEqual(err.mean(),diag["mean_error"],places=13)
            self.assertEqual(sum(len(set(x)&set(t)) for x,t in zip(full,expect)),diag["retained"])
            self.assertEqual(diag["first_same"],np.count_nonzero(full[:,0]==expect[:,0]))
            self.assertEqual(diag["rank_same"],np.count_nonzero(full==expect))

    def test_whole_image_and_zero(self):
        for x in [torch.tensor([[1.,0.]]).repeat(60,1),synthetic(5,12,7)]:
            g=db.Geometry(x,12)
            ids=[1,2,4]
            pos=np.flatnonzero(np.isin(g.q//12,ids))
            full=g.lists[:,:10]
            votes=np.bincount(full.ravel(),minlength=60)
            y,bad=vb.direct(g,full)
            expected=g.metrics(ids)
            actual=vb.measure(g,pos,votes,y)
            self.assertIn(bad,(0,60))
            self.assertEqual(actual["neighbors_sha"],expected["slots_sha"])
            self.assertAlmostEqual(actual["mean_error"],expected["mean_error"],places=12)
            for k in ["first_same","retained","all_ten","none_ten"]:
                self.assertEqual(actual[k],expected[k])

    def test_reject(self):
        g=db.Geometry(synthetic(3,12,7),12)
        for pos in [np.arange(10),np.arange(20)[::-1],np.arange(12,37),np.zeros(20,dtype=int)]:
            with self.assertRaises(ValueError):
                vb.lookup(g,pos)
        for ids,b in [(list("abc"),10),(list("aba"),12),(list("abc"),39)]:
            with self.assertRaises(ValueError):
                vb.choose(np.arange(36),ids,12,b)


if __name__=="__main__":unittest.main()
