import json
import os
from pathlib import Path
import unittest

import torch
from lt.offset_intervention import (BITS, MODES, coefficient, full_update, validate, ROOT,
                                    digest, tensor_hash, frozen_init, model_hash)


class OffsetTest(unittest.TestCase):
    def test_complete_cube(self):
        self.assertEqual(set(BITS),set(MODES))
        self.assertEqual(set(BITS.values()),set(range(8)))
        for n in (16,64):
            rng=torch.Generator().manual_seed(42)
            u=torch.randn((n,30),generator=rng)
            t=torch.randn(30,generator=rng)
            m,parts=coefficient(u,t)
            for name,bits in BITS.items():
                want=torch.zeros_like(u)
                for component in ("shared","object","spatial"):
                    if bits & BITS[component]:
                        want+=parts[component]
                torch.testing.assert_close(parts[name],want,rtol=1.e-6,atol=4.e-7)
            self.assertTrue(torch.equal(parts["native"],u))
            self.assertTrue(torch.equal(parts["mean"][0],m))
            self.assertTrue(torch.equal(parts["shared"][-1],t))
            self.assertLess(float(parts["spatial"].mean(0).abs().max()),2.e-7)

    def test_invariances(self):
        u=torch.arange(18).float().reshape(6,3)
        v=u.flip(0)+7
        a=torch.tensor([1.,2.,3.])
        _,x=coefficient(u,a)
        _,y=coefficient(v,a)
        self.assertTrue(torch.equal(x["spatial"].flip(0),y["spatial"]))
        self.assertTrue(torch.equal(x["object"]+7,y["object"]))
        self.assertTrue(torch.equal(x["shared"],y["shared"]))
        self.assertEqual(tensor_hash(x["shared"]),tensor_hash(a.repeat(6,1)))
        for wrong in (a.view(1,3),a.double(),a*float("nan")):
            with self.assertRaises(ValueError):
                coefficient(u,wrong)

    @unittest.skipUnless(os.environ.get("A6D_CPU")=="1","optional real checkpoint replay")
    def test_real_projection(self):
        from types import SimpleNamespace
        host=SimpleNamespace(device="cpu")
        for k in (16,64):
            cfg=json.loads(Path(f"configs/a6d-{k}.json").read_text())
            for job in cfg["jobs"]:
                c=dict(**cfg["common"],**job,init_sha256=digest(job["init"]),seed=42,side=448,
                       start=0,stop=None,stride=1,ref_k=[16],slots=[0],taps=[16],fields=["vis","type","loc","binding"])
                mean,expected=validate(c)
                model=frozen_init(c,host).eval()
                self.assertEqual(model_hash(model),expected)
                z=torch.randn((k,3584),generator=torch.Generator().manual_seed(20261228)).bfloat16()
                with torch.no_grad():
                    u=full_update(model,z)
                    _,parts=coefficient(u,mean)
                    y={name:(z.float()+v).bfloat16() for name,v in parts.items()}
                    self.assertTrue(torch.equal(y["native"],model(z)))
                    self.assertTrue(torch.equal(y["none"],z))
                    self.assertEqual(len(set(map(tensor_hash,y.values()))),8)
                    self.assertTrue(all(torch.isfinite(v).all() for v in y.values()))
                for field,val in (("offset_base","global"),("offset_sha256","0"),
                                  ("k",20),("slots",[1]),("offset_tensor","0"),("feature","map")):
                    with self.assertRaises(ValueError):
                        validate(dict(c,**{field:val}))

