"""CPU-only checks for the signed four-channel transform, source binding and phase order."""
from copy import deepcopy
import unittest
import numpy as np
import torch
import width_features as f
import width_verify as v
import phase_inference as ph


class Blocks(unittest.TestCase):
    def test_independent_matrix(self):
        t=f.Transform("cpu")
        rng=np.random.default_rng(41)
        a=rng.integers(-128,128,size=(7,f.D))
        x=torch.tensor(a,dtype=torch.bfloat16)
        y,before=t.project(x,audit=True)
        cols,signs=f.basis()
        direct=a[:,cols]
        expected=np.einsum("bid,ji->bjd",direct*signs,np.asarray(f.H,dtype=np.int64))/2
        np.testing.assert_array_equal(y[:4].float().numpy().transpose(1,0,2),direct)
        np.testing.assert_array_equal(before.numpy(),expected)
        np.testing.assert_array_equal(np.square(expected).sum((1,2)),np.square(a).sum(1))
        self.assertTrue(torch.equal(y[4:],torch.tensor(expected,dtype=x.dtype).transpose(0,1)))
        self.assertTrue(v.valid_sha(f.fingerprint()))
        self.assertEqual(set(np.unique(signs)),{-1,1})

    def test_real_cast(self):
        x=torch.tensor(np.random.default_rng(8).standard_normal((21,f.D)),dtype=torch.bfloat16)
        t=f.Transform("cpu")
        y,z=t.project(x,audit=True)
        self.assertEqual(y.shape,(8,21,f.Q))
        self.assertTrue((z!=y[4:].transpose(0,1).float()).any())
        with self.assertRaises(ValueError):t.one(x,"bad")
        with self.assertRaises(ValueError):t.one(x[:,1:],"c0")
        with self.assertRaises(ValueError):t.project(x.float())

    def test_support_omission(self):
        raw=torch.arange(3*f.N)[:,None]
        for i in range(3):
            subset=f.omit_image(raw,i)
            self.assertEqual(len(subset),2*f.N)
            self.assertFalse((subset//f.N==i).any())
            self.assertTrue((subset.diff(dim=0)>0).all())
        for i in (3,-1,False):
            with self.assertRaises(ValueError):f.omit_image(raw,i)
        self.assertIs(f.omit_image(raw,None),raw)

    def test_binding(self):
        d=np.zeros(v.SHAPE,np.float32)
        d[:,0]=np.arange(len(d))/15
        for j,m in enumerate(f.ALL):
            block=v.four(d,m)
            self.assertEqual(block.shape,(4,576))
            np.testing.assert_array_equal(block[1:],d[1+3*j:4+3*j])
        rec=dict(id="A",role="A",sha256="s",dataset="d",product="p")
        basis=dict(id="A",role="A",key="d/p",image="s",n=32,support_index=None,
                   visual="0"*64,signature="1"*64,query=["a"*64]*3,merger=v.rv.sha_array(d[0]))
        b="b"*64
        row=dict(basis,bank=b,checks=[dict(masks=0,masked_changes=0,masked_gap=0.) for i in range(3)])
        v.check_row(row,rec,basis,b,d,False)
        for k,val in (("bank","1"*64),("support_index",0),("query",["a"*64]*2),("signature","wrong")):
            with self.assertRaises(AssertionError):v.check_row(dict(row,**{k:val}),rec,basis,b,d,False)
        other=deepcopy(row)
        other["checks"][0]["masked_changes"]=1
        with self.assertRaises(AssertionError):v.check_row(other,rec,basis,b,d,False)

    def test_phase_keys(self):
        label,source,other,names,checks=ph.family("D56p")
        self.assertEqual((label,source,other),("S56","G56","W"))
        self.assertEqual(names["W"],tuple("r56_"+a for a in f.W))
        self.assertEqual(names["C"],tuple("r56_"+a for a in f.C))
        self.assertEqual(checks[0],("W","C"))
        self.assertEqual(len(checks),9)
        with self.assertRaises(ValueError):ph.family("D56q")
