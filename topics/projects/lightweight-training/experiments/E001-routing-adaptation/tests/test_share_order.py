import math
import unittest

import torch

from lt.key_share import split_suffix,validate
from lt.share_order import ARMS, LOCK, INIT, VERSION, panels


class OneQuestion(unittest.TestCase):
    def setUp(self):
        self.g=torch.Generator().manual_seed(20261228)
        self.q,self.k,self.v=(torch.randn(1,3,10,8,generator=self.g) for i in range(3))
        self.member=torch.tensor([True, False, True, False])

    def reference(self,p):
        out=[]
        for i in range(6,10):
            scores=self.q[:,:,i:i+1]@self.k[:,:,:i+1].transpose(-1,-2)/math.sqrt(8)
            shift=math.log(4.)
            if p=="CL":
                shift=scores[...,2:6].logsumexp(-1,keepdim=True)-scores[...,[2,4]].logsumexp(-1,keepdim=True)
            scores[...,[2,4]]+=shift
            scores[...,[3,5]]=-torch.inf
            out.append(scores.softmax(-1)@self.v[:,:,:i+1])
        return torch.cat(out,2)

    def test_live(self):
        for p in ("CL","C4"):
            out,native,used,err=split_suffix(self.q,self.k,self.v,2,6,self.member,policy=p)
            torch.testing.assert_close(out,self.reference(p),atol=5e-7,rtol=1e-6)
            self.assertLess(err.max(),1e-6)
            dense=split_suffix(self.q,self.k,self.v,2,6,torch.ones_like(self.member))[1]
            if p=="CL":
                torch.testing.assert_close(used,dense,atol=0,rtol=0)
            else:
                torch.testing.assert_close(used,4*native/(1+3*native))

    def test_masked_values_and_live_keys(self):
        def out(k,v,policy="CL"):
            return split_suffix(self.q,k,v,2,6,self.member,policy=policy)[0]
        a=out(self.k,self.v)
        v=self.v.clone()
        v[:,:,[3,5]]+=20
        self.assertTrue(torch.equal(a,out(self.k,v)))
        k=self.k.clone()
        k[:,:,[3,5]]+=20
        self.assertFalse(torch.equal(a,out(k,self.v)))
        self.assertTrue(torch.equal(out(k,self.v,"C4"),out(self.k,self.v,"C4")))
        with self.assertRaises(ValueError):
            split_suffix(self.q,k,v,2,6,self.member,target=torch.ones(1,3,4),policy="CL")

    def test_scope(self):
        for order in ("forward","reverse"):
            ps=panels(order)
            c=dict(action="eval",panels=ps,share_order=order,deterministic=True,share_version=VERSION,
                   stop=None,start=0,stride=1,fields=["vis"],micro_eval=1,require_cache=True,
                   adapter="k5_full",init_sha256=INIT["k5_full"],arch="m512",side=448,slots=[0],ref_k=[16],
                   k=64,taps=[16],key_share="wide",routes=["wide__"+a for a in ARMS],
                   manifests={p+".jsonl":LOCK[p] for p in ps})
            validate(c)
            for bad in (dict(fields=["vis","loc"]),dict(k=16),dict(init_sha256="x"),
                        dict(manifests={}),dict(core_context="cross"),dict(micro_eval=4)):
                with self.assertRaises(ValueError):
                    validate({**c,**bad})

