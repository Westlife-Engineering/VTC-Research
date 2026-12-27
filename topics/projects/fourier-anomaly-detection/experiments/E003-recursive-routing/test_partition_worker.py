"""R104 transport, FP32 means, mask isolation and paired positions without accelerator access."""
from dataclasses import dataclass
import unittest

import numpy as np
import torch

import partition_core as pc
import partition_worker as w
import partition_verify as v


@dataclass
class Prompt:
    query: torch.Tensor
    hidden: torch.Tensor
    qpos: torch.Tensor


def sample():
    rng = np.random.default_rng(42)
    q = torch.from_numpy(rng.standard_normal((576,21))).to(torch.bfloat16)
    pos = torch.arange(576)+4
    h = torch.full((1,613,21),123,dtype=q.dtype)
    h[0,pos] = q
    return Prompt(q,h,pos)


class TestTransport(unittest.TestCase):
    def test_centers(self):
        a,m = w.static_groups()
        self.assertTrue(np.array_equal(a,v.STATIC))
        self.assertTrue(np.array_equal(m,v.STATIC_GROUP))
        self.assertTrue(np.array_equal(np.sort(m[m>=0]),np.arange(576)))
        q = torch.arange(576).to(torch.bfloat16)[:,None]
        for j,center in enumerate(a[:24]):
            self.assertEqual(center,j+24)
            self.assertEqual(float(w.means(q,m)[j,0]),center)

    def test_reduction(self):
        q = sample().query
        d = w.edge_squares(q)
        p = pc.select(d)
        self.assertEqual(set(p.sizes),{1,2,3,4})
        ref = v.active_hash(q,p.anchors,p.members,"mean")
        self.assertEqual(w.sha_tensor(w.means(q,p.members)),ref)
        q = q.clone()
        q[-1] = 10000
        y = w.means(q,p.members)
        self.assertEqual(int((y[:,0]>900).sum()),1)
        for i,row in enumerate(p.members):
            if p.sizes[i]==1:
                self.assertTrue(torch.equal(y[i],q[row[0]]))

    def test_mean_order_and_zero_padding(self):
        m = np.tile(np.arange(4),(192,1))
        q = torch.zeros(576,1,dtype=torch.bfloat16)
        q[:4,0] = torch.tensor([2.**28,1.,-2.**28,1.])
        self.assertEqual(w.means(q,m)[0].item(),0.)
        q[1],q[0] = 0,9
        q[2] = 3
        m[:,3] = -1
        self.assertEqual(w.means(q,m)[0].item(),4.)

    def test_allocation(self):
        q = sample().query
        risk = np.zeros(576,np.float32)
        risk[pc.CELLS[-1,-1]]=2
        g,proof = w.allocate(q,risk)
        plans,d = v.recover(proof,risk)
        self.assertLess(v.check_distances(q,d),1e-6)
        self.assertEqual(list(plans["risk"].counts),[2]*47+[1]*96+[2])
        for k,p in plans.items():
            self.assertTrue(np.array_equal(g[k][0],p.anchors))
            self.assertTrue(np.array_equal(g[k][1],p.members))
        for k in pc.MODES:
            other,_ = w.allocate(q,risk[::-1].copy())
            self.assertTrue(np.array_equal(other[k][1],g[k][1]))

    def test_intervention(self):
        p = sample()
        x0,h0 = p.query.clone(),p.hidden.clone()
        parts,_ = w.allocate(p.query,np.zeros(576,np.float32))
        for name,(a,m) in parts.items():
            full,i,z = w.layout(p,a,m,"mean")
            single,j,b = w.layout(p,a,m,"medoid")
            self.assertIs(single,p)
            self.assertTrue(torch.equal(b,p.query[j]) and torch.equal(i,j))
            self.assertTrue(torch.equal(full.query[i],z))
            self.assertTrue(torch.equal(full.hidden[0,p.qpos[i]],z))
            self.assertFalse(torch.equal(b,z))
            mask = torch.ones(613,dtype=torch.bool)
            mask[p.qpos[i]]=False
            self.assertTrue(torch.equal(full.hidden[:,mask],h0[:,mask]))
            self.assertTrue(torch.equal(full.hidden[0,p.qpos],full.query))
            self.assertTrue(torch.equal(x0,p.query) and torch.equal(h0,p.hidden))

    def test_bad_inputs(self):
        p=sample()
        a,m=w.static_groups()
        with self.assertRaises(AssertionError):
            w.layout(p,a[::-1],m,"mean")
        with self.assertRaises(AssertionError):
            w.means(p.query.float(),m)
        with self.assertRaises(AssertionError):
            w.edge_squares(torch.zeros_like(p.query))
        m[0,0]=-1
        with self.assertRaises(AssertionError):
            w.means(p.query,m)
