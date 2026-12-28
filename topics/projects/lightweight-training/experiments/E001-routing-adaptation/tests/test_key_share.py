"""Independent masked attention references. CPU only."""
import unittest
import torch
from torch.nn import functional as F

from lt.key_share import ShareMode, split_suffix, describe, validate, SMOKE, VERSION


class KeyShare(unittest.TestCase):
    def setUp(self):
        self.size = (2,3,14,8)
        self.lengths = [11,14]
        self.g = torch.Generator().manual_seed(284)
        self.q,self.k,self.v = [torch.randn(self.size,generator=self.g) for _ in range(3)]
        self.member = torch.tensor([False,True,True,False])
        self.mask = torch.zeros(2,1,14,14).masked_fill(torch.ones(14,14,dtype=torch.bool).triu(1),-torch.inf)

    def reference(self, member, target=None):
        scores = self.q.double() @ self.k.double().transpose(-1,-2) / 8**.5 + self.mask
        group = torch.zeros(14,dtype=torch.bool)
        group[3:7] = member
        scores[...,7:,3:7].masked_fill_(~member,-torch.inf)
        if target is not None:
            # Independently impose the required odds by a logit shift.
            x = scores[...,7:,:]
            native = x.softmax(-1)[...,group].sum(-1)
            shift = target.double().logit() - native.logit()
            scores[...,7:,group] += shift.unsqueeze(-1)
        p = scores.softmax(-1)
        return (p @ self.v.double()).float(), p[...,7:,group].sum(-1).float()

    def test_endpoints_and_directed_shift(self):
        for group in (self.member,torch.ones_like(self.member),self.member.roll(1)):
            for donor in (None, torch.rand((2,3,7), generator=self.g)*.98+.01):
                output,native,used,err = split_suffix(self.q,self.k,self.v,3,7,group,donor)
                ref,p = self.reference(group, donor)
                torch.testing.assert_close(output,ref[...,7:,:],rtol=1e-6,atol=7e-7)
                torch.testing.assert_close(used,p,rtol=1e-6,atol=5e-7)
                torch.testing.assert_close(native,self.reference(group)[1],rtol=1e-6,atol=5e-7)
                self.assertLess(float(err.max()),2e-6)

    def run_mode(self, donor):
        mode = ShareMode((3,7),self.lengths,self.member,donor=donor,heads=3,width=8)
        with torch.no_grad(),mode:
            outputs = [F.scaled_dot_product_attention(self.q,self.k,self.v,attn_mask=self.mask,
                                                       dropout_p=0.,is_causal=False) for _ in range(2)]
        p, n, e = mode.finish(2)
        return outputs[0],p,n

    def test_locality(self):
        original = F.scaled_dot_product_attention(self.q,self.k,self.v,attn_mask=self.mask)
        ref,p = self.reference(self.member)
        x,pt,_ = self.run_mode(None)
        y,_,native = self.run_mode(pt)
        self.assertTrue(torch.equal(pt,native) and torch.equal(x,y))
        self.assertTrue(torch.equal(x[:,:,:7], original[:,:,:7]))
        self.assertTrue(torch.equal(x[0,:,11:],original[0,:,11:]))
        for i,n in enumerate(self.lengths):
            torch.testing.assert_close(x[i,:,7:n],ref[i,:,7:n])
        self.assertTrue(torch.equal(original,F.scaled_dot_product_attention(
            self.q,self.k,self.v,attn_mask=self.mask)))
        out, used, _ = self.run_mode(pt*.8)
        self.assertFalse(torch.equal(x,out))
        self.assertTrue(torch.equal(used,pt*.8))

    def test_causal_and_padding(self):
        x,p,_ = self.run_mode(None)
        for inp in (self.k,self.v,self.q):
            inp[:,:,11:] = torch.randn(inp[:,:,11:].shape,generator=self.g)*5
        y,pp,_ = self.run_mode(None)
        self.assertTrue(torch.equal(x[:,:,:11],y[:,:,:11]))
        self.assertTrue(torch.equal(p[0,0,:,:4],pp[0,0,:,:4]))
        self.assertEqual(describe(p,[11,11],7),describe(pp,[11,11],7))
        self.assertNotEqual(describe(p,self.lengths,7)["sha256"],describe(pp,self.lengths,7)["sha256"])

    def test_bfloat(self):
        q,k,v = [t.bfloat16() for t in (self.q,self.k,self.v)]
        group = self.member
        y,p,_,_ = split_suffix(q,k,v,3,7,group)
        self.assertEqual(y.dtype,torch.bfloat16)
        self.assertEqual(p.dtype,torch.float32)
        self.assertTrue(torch.isfinite(y).all())
        for donor in (torch.ones_like(p),torch.zeros_like(p)):
            out,_,_,e=split_suffix(q,k,v,3,7,group,donor)
            self.assertLess(float(e.max()),2e-6)
            self.assertTrue(torch.isfinite(out).all())

    def test_reject(self):
        with self.assertRaises(ValueError):
            self.run_mode(torch.zeros(2,3,1))
        with self.assertRaises(ValueError):
            m = ShareMode((3,7),self.lengths,self.member,heads=3,width=8)
            with m:
                F.scaled_dot_product_attention(self.q,self.k,self.v)
        with self.assertRaises(ValueError):
            m.finish(2)

    def test_validate(self):
        c = dict(key_share="wide",action="eval",panels=["dev1"],stop=8,start=0,stride=1,side=448,
                 slots=[0],ref_k=[16],taps=[16],k=64,arch="m512",adapter="k3_full",require_cache=True,
                 init="checkpoint",fields=["vis","type","loc","binding"],micro_eval=4,
                 deterministic=True,share_version=VERSION,routes=["wide__"+a for a in SMOKE])
        validate(c)
        for p in (dict(action="train"),dict(stop=None),dict(key_access="wide"),dict(k=16),
                  dict(routes=c["routes"][::-1]),dict(feature="map")):
            with self.assertRaises(ValueError):
                validate(dict(c,**p))
