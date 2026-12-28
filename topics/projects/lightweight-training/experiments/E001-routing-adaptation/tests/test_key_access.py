"""K1. Algebraic endpoints, actual bias scopes and 16 inside 64 for both selection rules."""
from pathlib import Path
import json
import math
import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from lt import key_access as ka
from lt.routes import Routes
from lt.mass import mask
from lt.host import make_slots


def packed(length,dtype=torch.float64):
    return torch.zeros(length,8,dtype=dtype),torch.zeros(3,length,dtype=torch.long),[],[(2,18),(21,85)]


class RestrictedKeys(unittest.TestCase):
    def setUp(self):
        self.idx=torch.arange(64)
        self.core=self.idx[1::4]

    def test_inner_and_tail(self):
        batch=[packed(91),packed(98)]
        for name in ka.NAMES:
            spec,meta=ka.restriction(self.idx,self.core,name)
            bias=mask(batch,spec)[:,0]
            self.assertTrue((bias.triu(1)[0][torch.ones(98,98,dtype=torch.bool).triu(1)]<-1e30).all())
            self.assertTrue((bias[:,85:91,2:18]==0).all())
            for b,item in enumerate(batch):
                for i in (21,24,81,84,85,len(item[0])-1):
                    active=(meta["scope"]=="all" or (i<85)==(meta["scope"]=="inner"))
                    for j in range(21,min(i+1,85)):
                        val=0.
                        if active:
                            val=math.log(meta["gain"]) if j-21 in meta["active"] else -math.inf
                        self.assertAlmostEqual(float(bias[b,i,j]),val,places=6)
            self.assertEqual(meta["overlap"],0 if name=="rest" else 16)
        _,meta=ka.restriction(self.idx,self.idx[:16],"offset")
        self.assertEqual(meta["overlap"],0)
        self.assertEqual(meta["active"],list(range(32,48)))

    def test_causal_removal(self):
        # At any depth the reachable states must match native compaction.
        gen=torch.Generator().manual_seed(82)
        x=torch.randn(91,8,dtype=torch.float64,generator=gen)
        live=torch.cat([torch.arange(21),21+self.core,torch.arange(85,91)])
        y=x[live]
        spec,_=ka.restriction(self.idx,self.core,"both")
        bias=mask([packed(len(x))],spec)
        z,_=ka.restriction(self.idx,self.core,"dense")
        def step(v,b=None):
            return v+sdpa(v[None,None],v[None,None],v[None,None],
                          attn_mask=b,is_causal=b is None)[0,0]*.1
        torch.testing.assert_close(step(x),step(x,mask([packed(len(x))],z)))
        for _ in range(4):
            x,y=step(x,bias),step(y)
            torch.testing.assert_close(x[live],y,rtol=1e-9,atol=1e-9)

    def test_route_and_bounds(self):
        gen=torch.Generator().manual_seed(42)
        def sample():
            return dict(hw=(16,16),z=torch.randn(256,40,generator=gen),
                        h16=torch.randn(256,4,8,generator=gen))
        r=Routes(sample(),[sample()])
        for name in ("wide","div"):
            slots=make_slots(r,name,64,[16])
            before=slots[-1]["z"].clone()
            for p in ka.NAMES:
                spec=ka.apply(r,slots,name,p)
                meta=slots[-1]["meta"]["key_access"]
                self.assertEqual(meta["core"],r.route(name,16)["idx"].tolist())
                self.assertTrue(torch.isfinite(spec[0]).sum()==len(meta["active"]))
                self.assertTrue(torch.equal(slots[-1]["z"],before))
        for wrong in (self.core[:-1],self.core.flip(0),self.core+80):
            with self.assertRaises(AssertionError):
                ka.restriction(self.idx,wrong,"tail")

    def test_live_config(self):
        spec=json.loads((Path(__file__).resolve().parents[1]/"configs/k1.json").read_bytes())
        for job in spec["jobs"]:
            c=dict(side=448,ref_k=[16],slots=[0],taps=[16],fields=["vis","type","loc","binding"])
            c.update(spec["common"])
            c.update(job)
            ka.validate(c)
            with self.assertRaises(AssertionError):
                ka.validate({**c,"action":"train"})


if __name__=="__main__":
    unittest.main()
