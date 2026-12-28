"""K8 objective invariants and a differentiable short-prefix CPU check."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from lt import core_context,hidden_delta as k8
from lt.hidden_reference import normalized
from lt.locks import ROOT


class Loss(unittest.TestCase):
    def setUp(self):
        self.t=torch.randn((3,3,16,13),generator=torch.Generator().manual_seed(109))
        self.d=normalized(self.t[2])-normalized(self.t[1])
        self.scale=float(k8.energy(self.d))

    def test_decomposition(self):
        c=k8.target(self.d,"common",None)
        s=k8.target(self.d,"spatial",None)
        self.assertTrue(torch.allclose(c+s,self.d,atol=1e-7))
        self.assertAlmostEqual(float(k8.energy(c)+k8.energy(s)),self.scale,places=5)
        self.assertAlmostEqual(float((c*s).sum(-1).mean()),0.,places=6)
        self.assertTrue(torch.equal(-k8.target(self.d,"reverse",None),self.d))
        self.assertEqual(k8.target(self.d,"null",None).count_nonzero(),0)
        with self.assertRaises(ValueError):
            k8.target(self.d,"none",None)

    def test_permutation(self):
        idx=k8.permutation()
        self.assertEqual(sorted(idx),list(range(16)))
        self.assertTrue(all(i!=j for i,j in enumerate(idx)))
        t=k8.target(self.d,"permute",None)
        self.assertTrue(torch.equal(t,self.d[:,idx,:]))
        self.assertAlmostEqual(float(k8.energy(t)),self.scale,places=5)
        self.assertTrue(torch.allclose(t.mean(1),self.d.mean(1),atol=1e-7))

    def test_initial_loss(self):
        h=self.t[0].detach().requires_grad_()
        for mode in k8.TARGETS:
            a,b,r=k8.losses(h,self.t,mode,self.scale)
            self.assertAlmostEqual(float(b),1.)
            self.assertEqual(r["movement"],0)
            self.assertEqual(r["exact"],48)
            self.assertAlmostEqual(r["penalty"],r["goal"]/self.scale,places=5)
            grad=torch.autograd.grad(a,h)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(bool(grad.count_nonzero()),mode not in ("task","null"))
        for mode in k8.TARGETS:
            _,_,v=k8.losses(self.t[2],self.t,mode,self.scale)
            target=v["movement"]+v["goal"]-2*v["target_dot"]
            self.assertAlmostEqual(target,self.scale*v["penalty"],places=5)
        self.assertAlmostEqual(float(k8.losses(self.t[2],self.t,"direct",self.scale)[0]),0.,places=6)
        with self.assertRaises(ValueError):
            k8.losses(h,self.t.requires_grad_(),"task",self.scale)

    def test_protocol(self):
        from lt.hidden_reference import TUNE,SOURCE
        spec=json.loads((Path(os.environ["LT_EXP"])/"configs/k6-train.json").read_text())
        c=dict(**spec["common"],**spec["jobs"][0],init_sha256=SOURCE,
               seed=42,side=448,taps=[16],slots=[0],ref_k=[16],start=0,stop=None,stride=1,
               manifests={"tune":TUNE},delta_version=k8.VERSION)
        for mode in k8.TARGETS:
            c.update(hidden_delta=mode,label="K8-"+mode)
            k8.validate(c)
        for opts in [dict(action="eval"),dict(k=64),dict(core_context="self"),
                     dict(epochs=2),dict(stop=16),dict(train_mass="zero")]:
            with self.assertRaises(ValueError):
                k8.validate(dict(c,**opts))

    @unittest.skipUnless(os.environ.get("K8_TUNE")=="1","training-only cache replay")
    def test_projection(self):
        from test_hidden_reference import Tiny,config
        from lt.data import load_rows
        from lt.learn import frozen_init,inputs
        from lt.routes import Routes
        from lt.routes_map_extract import load
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        row=load_rows(ROOT/"manifests/tune.jsonl")[0]
        self.assertEqual((row["role"],row["support_role"]),("train","train"))
        a=load(row["view_id"],row["image_sha256"])[0]
        b=load(row["support_view_ids"][0],row["support_sha256s"][0])[0]
        routes=Routes(a,[b])
        host=Tiny(routes)
        c=config()
        base=frozen_init(c,host).eval().requires_grad_(False)
        mode=k8.ref.DepthMode
        with patch.object(k8.ref,"DepthMode",lambda arm,bank:mode(arm,bank,heads=1,width=8)):
            info,h=k8.ref.example(host,base,row)
        info=json.loads(json.dumps(info))
        c.update(action="train",k=16,core_context="cross",core_version=core_context.VERSION,hidden_delta="delta")
        torch.manual_seed(42)
        m=frozen_init(c,host).train()
        objective=k8.Objective(c,h[None],[info],info["blocks"]["13"]["effect"])
        slots=inputs(routes,"wide",16,c,m)
        examples=[(host.pack(slots,q,m),q) for q in (row["questions"][k] for k in k8.SINGLES)]
        logits,loss,stats,main=objective.forward(host,dict(i=0),examples,slots,probe=True)
        self.assertEqual(stats["exact"],48)
        self.assertTrue(torch.equal(main,loss))
        self.assertAlmostEqual(float(main),1.,places=5)
        loss.backward()
        self.assertGreater(m.up.weight.grad.norm(),0)
        self.assertEqual(m.down.weight.grad.count_nonzero(),0)
        self.assertTrue(all(p.grad is None for p in m.base.parameters()))
        info["qids"].reverse()
        with self.assertRaises(ValueError):
            objective.forward(host,dict(i=0),examples,slots)
