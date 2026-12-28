import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from lt.host import Adapter
from lt.learn import frozen_init, inputs, stream
from lt.route_conditioning import (NAMES, MODES, OFF, SHA,
                                   code_vector, decode, deploy, validate)


def configs():
    a = json.loads((Path(__file__).resolve().parents[1]/"configs/a4.json").read_bytes())
    return [dict(a["common"],**j,manifests={"warm":SHA},seed=42,taps=[16],start=0,stop=None,
                 stride=1,slots=[0],ref_k=[16],side=448) for j in a["jobs"]]


class RouteConditioning(unittest.TestCase):
    def test_code(self):
        z=torch.tensor([code_vector(i) for i in range(3)])
        torch.testing.assert_close(z.sum(0),torch.zeros(3))
        torch.testing.assert_close(z@z.T,1.5*torch.eye(3)-.5)
        self.assertEqual(code_vector(OFF),(0.,0.,0.))
        with self.assertRaises(ValueError):
            code_vector(4)

    def test_training_balance(self):
        rows=[dict(view_id=str(i),support_view_ids=["r"],questions={}) for i in range(3072)]
        streams=[]
        for c in configs():
            validate(c)
            a=stream(rows,c)
            self.assertEqual(a,stream(rows,c))
            counts=Counter((v["route"],v["training_code"]) for v in a)
            if c["code_policy"]=="shuffle":
                self.assertEqual(sorted(counts.values()),[341]*6+[342]*3)
            elif c["code_policy"]=="true":
                self.assertEqual(counts,{(n,i):1024 for i,n in enumerate(NAMES)})
            else:
                self.assertEqual(counts,{(n,0):1024 for n in NAMES})
            streams.append([r.pop("training_code") for r in a])
        self.assertEqual(streams[:3],streams[3:])

    def test_initial_and_dynamic(self):
        for c in configs():
            torch.manual_seed(42)
            m=frozen_init(c,SimpleNamespace(device="cpu"))
            self.assertEqual(sum(p.numel() for p in m.parameters()),3677184)
            torch.manual_seed(42)
            base=Adapter("m512")
            for k,p in base.state_dict().items():
                self.assertTrue(torch.equal(p,m.state_dict()[k]))
            x=torch.randn(c["k"],3584)
            def v(i):
                return m(x,torch.tensor(code_vector(i)).expand(len(x),-1))
            self.assertTrue(torch.equal(v(0),base(x)))
            v(0).square().mean().backward()
            self.assertEqual(m.table.grad.norm(),0)
            with torch.no_grad():
                m.up.weight.normal_(std=.01)
                m.table.normal_(std=.01)
            m.zero_grad(set_to_none=True)
            expected=F.linear(F.gelu(m.down(x)),m.up.weight,m.up.bias)+x
            torch.testing.assert_close(v(OFF),expected)
            torch.testing.assert_close(sum(v(k) for k in range(3))/3,v(OFF),rtol=1e-5,atol=1e-6)
            v(1).square().mean().backward()
            self.assertGreater(float(m.table.grad.norm()),0)
            torch.testing.assert_close(m.table.grad.sum(0),torch.zeros(1024))

    def test_controls(self):
        for mode in MODES:
            for n in deploy(mode):
                r,t = decode(n,mode)
                if n.endswith("__off"):
                    self.assertEqual(t,OFF)
                elif r=="global" or mode=="shared":
                    self.assertEqual(t,0)
                else:
                    self.assertEqual(NAMES[t]==r,n.endswith("__true"))
        with self.assertRaises(ValueError):
            decode("global__true","true")
        c=configs()[0]
        with self.assertRaises(AssertionError):
            validate(dict(c,routes=["div","wide","pool"]))

    @unittest.skipUnless(os.environ.get("A4_CACHE")=="1","optional training cache replay")
    def test_cache_controls(self):
        from lt.routes_map_extract import panel,load
        from lt.routes import Routes
        from lt.host import make_slots
        first=panel()[0]
        q=load(first["view_id"],first["image_sha256"])[0]
        ref=load(first["support_view_ids"][0],first["support_sha256s"][0])[0]
        pair=Routes(q,[ref])
        for k in (16,64):
            cfg=dict(configs()[0],k=k,action="eval")
            for r in NAMES:
                ref0,q0=make_slots(pair,r,k,[16])
                for code in ("true","off","plus","minus"):
                    ref1,q1=inputs(pair,r+"__"+code,k,cfg)
                    for a,b in ((ref0,ref1),(q0,q1)):
                        self.assertTrue(torch.equal(a["idx"],b["idx"]) and torch.equal(a["z"],b["z"]))
                    self.assertEqual(q0["sources"],q1["sources"])
                    self.assertTrue(q1["extra"].shape==(k,3) and "extra" not in ref1)

