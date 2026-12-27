import unittest
import numpy as np
import torch
from bank.router import _residual_gram
import within_residual as w


class Geometry(unittest.TestCase):
    def test_tied_clipped(self):
        g=np.full((14,14),1.5,dtype=np.float32)
        g[0,1]=1.1
        np.fill_diagonal(g,100.)
        idx,ties=w.closest(g)
        for j,v in enumerate(idx):
            self.assertEqual(list(v),[i for i in range(14) if i!=j][:10])
        self.assertEqual(ties,{1:14,10:14})
        self.assertTrue(np.all(np.diag(g)==100))

    def test_invalid(self):
        for g in [np.eye(10,dtype=np.float32),np.eye(20),np.zeros((12,11),dtype=np.float32),
                  np.full((19,19),np.nan,dtype=np.float32)]:
            with self.assertRaises(ValueError):w.closest(g)
        with self.assertRaises(KeyError):w.needs("c18_p_j")

    def test_nearest(self):
        a=np.random.default_rng(34).normal(size=(576,9)).astype(np.float32)
        a/=np.linalg.norm(a,axis=1,keepdims=True)
        g=a@a.T
        idx,ties=w.closest(g)
        w.check_order(g,idx,"query")
        self.assertTrue((idx!=np.arange(576)[:,None]).all())
        self.assertLessEqual(ties[1],576)
        q=torch.from_numpy(a)
        t=torch.from_numpy(idx)
        r,n=w.centered(q,q,t,audit=True)
        self.assertTrue(np.array_equal(r,_residual_gram(q,q,t).numpy()))
        self.assertEqual(n,0)
        centered,n=w.centered(q,q,t[:,:1],audit=True)
        self.assertEqual(n,0)
        m=idx[:,0]
        j=np.flatnonzero(m[m]==np.arange(576))
        self.assertTrue(len(j)>0)
        self.assertTrue(np.allclose(centered[j,m[j]],-1,rtol=2.e-6))

    def test_grid(self):
        idx,ties=w.spatial()
        w.check_order(None,idx,"grid")
        self.assertEqual(list(idx[0]),[1,24,25,2,48,26,49,50,3,72])
        self.assertGreater(ties[10],0)
        with self.assertRaises(AssertionError):w.check_order(None,np.roll(idx,1,axis=1),"grid")

    def test_fallback(self):
        q=torch.eye(6,dtype=torch.float32)
        idx=torch.arange(6)[:,None]
        r,n=w.centered(q,q,idx,audit=True)
        self.assertEqual(n,6)
        np.testing.assert_array_equal(r,np.eye(6))
        with self.assertRaises(ValueError):w.centered(q,q,idx.int())
        with self.assertRaises(ValueError):w.centered(q,q,idx[:5])
        with self.assertRaises(ValueError):w.centered(q,q,idx.expand(-1,2))

    def test_identity_and_rotation_counts(self):
        j=np.arange(576)
        near=(j^1)[:,None]
        result=w.relation(near,near,True)
        self.assertEqual((result["self_count"],result["mutual"],result["overlap"]),(0,576,576))
        self.assertEqual(result["manhattan"],576)
        other=((j+288)%576)[:,None]
        m=w.relation(other,np.roll(other,288,axis=0),True)
        self.assertEqual((m["self_count"],m["mutual"],m["overlap"]),(576,0,0))
        m=w.relation(near,near,False)
        self.assertNotIn("self_count",m)
