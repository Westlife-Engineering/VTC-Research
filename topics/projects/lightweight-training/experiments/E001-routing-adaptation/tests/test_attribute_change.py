"""J4. Invariance, opposite cases and frozen-feature training on a real batch."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
import unittest

from lt import attribute_change as j
from lt.locks import ROOT,digest


def cfg(name,i=0):
    p=Path(os.environ["LT_EXP"])/"configs"/("j4-train-"+name+".json")
    spec=json.loads(p.read_text())
    return dict(**spec["common"],**spec["jobs"][i],init_sha256=j.INIT,seed=42,taps=[16],
                slots=[0],ref_k=[16],side=448,start=0,stop=None,stride=1,manifests={"x":j.LOCK})


class Change(unittest.TestCase):
    def setUp(self):
        self.a=torch.tensor([[2.,1.,-2.,1.],[-1.,3.,0.,-1.]],dtype=torch.float64)
        self.b=torch.cat([self.a,self.a**2],1)

    def test_independent_formula(self):
        z,y=self.a,self.b
        o,stats=j.penalties(z,[0,1],y)
        logits=(z[0]-z[1])*.5
        e=lambda t,b:-t.log_softmax(-1)[b]
        self.assertAlmostEqual(float(o["raw_change"]),float((e(logits,0)+e(-logits,1))*.5))
        self.assertAlmostEqual(float(o["raw_point"]),float((e(z[0],0)+e(z[1],1))*.5))
        v=y-y.mean(1,keepdim=True)
        self.assertAlmostEqual(float(o["keep"]),float((v[0]-v[1]).square().sum()/(2*v.square().sum())))
        self.assertAlmostEqual(stats["r"],float(z.var(1,unbiased=False).mean().sqrt()))
        self.assertLess(o["raw_change"],j.penalties(z,[1,0],y)[0]["raw_change"])

    def test_symmetry(self):
        one,_=j.penalties(self.a,[0,1],self.b)
        other,_=j.penalties(self.a.flip(0),[1,0],self.b.flip(0))
        with_bias,_=j.penalties(self.a+torch.tensor([[4.],[-3.]]),[0,1],self.b-3.)
        scaled,_=j.penalties(self.a*2,[0,1],self.b*3)
        for k in j.FACTORS:
            self.assertAlmostEqual(float(one[k]),float(other[k]))
            self.assertAlmostEqual(float(one[k]),float(with_bias[k]))
            if not k.startswith("raw"):
                self.assertAlmostEqual(float(one[k]),float(scaled[k]))
        self.assertNotAlmostEqual(float(one["raw_change"]),float(scaled["raw_change"]))

    def test_common_bias_and_ties(self):
        z=torch.zeros_like(self.a,requires_grad=True)
        y=torch.zeros_like(self.b,requires_grad=True)
        o,s=j.penalties(z,[0,1],y)
        sum(o.values()).backward()
        self.assertTrue(torch.isfinite(z.grad).all() and torch.isfinite(y.grad).all())
        self.assertEqual(o["keep"],0.)
        self.assertEqual(s,dict(r=0.,s=0.))
        p,c=j.choices(self.a,[0,1])
        q,d=j.choices(self.a+torch.tensor([4,0,0,0]),[0,1])
        self.assertNotEqual(float(p),float(q))
        self.assertEqual(float(c),float(d))
        with self.assertRaises(ValueError):
            j.choices(self.a,[0,0])

    def test_derivative(self):
        a,b=self.a.requires_grad_(),self.b.requires_grad_()
        def f(x,y):
            return tuple(j.penalties(x,[0,1],y)[0].values())
        self.assertTrue(torch.autograd.gradcheck(f,(a,b)))
        terms,_=j.penalties(a,[0,1],b)
        for k,t in terms.items():
            x=b if k=="keep" else a
            grad=torch.autograd.grad(t,x,retain_graph=True)[0]
            self.assertTrue((grad.norm(dim=1)>0).all())
            if not k.startswith("raw"):
                self.assertAlmostEqual(float((x*grad).sum()),0.)

    def test_mixed_options(self):
        for name in ("map","peak"):
            for i in range(8):
                j.validate(cfg(name,i))
        for opts in (dict(contrast="task"),dict(k=16),dict(control="aligned"),dict(stop=8),
                     dict(slots=[0,1]),dict(feature="constant"),dict(init_sha256="bad")):
            with self.assertRaises(ValueError):
                j.validate(dict(cfg("map"),**opts))

    @unittest.skipUnless(os.environ.get("J4_TRAIN_TEST")=="1","locked training-only replay")
    def test_cache(self):
        from lt.routes import Routes
        from lt.routes_map_extract import load
        from lt.data import load_rows
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        path=ROOT/"manifests/j4_attribute_384.jsonl"
        self.assertEqual(digest(path),j.LOCK)
        rows=load_rows(path)
        bad=deepcopy(rows)
        bad[0],bad[2]=bad[2],bad[0]
        with self.assertRaises(ValueError):
            j.bind(bad,cfg("map"))
        cache={}
        for r in rows[:8]:
            self.assertEqual((r["role"],r["support_role"]),("train","train"))
            q=load(r["view_id"],r["image_sha256"])[0]
            ref=load(r["support_view_ids"][0],r["support_sha256s"][0])[0]
            cache[r["view_id"]]=Routes(q,[ref])

        def pack(slots,q,m):
            v=slots[-1]
            z=m(v["z"],v["extra"])
            v["adapted"]=z.detach()
            return z,v["idx"].repeat(3,1),list(range(len(q["letters"]))),None

        host=SimpleNamespace(device="cpu",images=lambda r,*a,**kw:cache[r["view_id"]],pack=pack,
                  logits=lambda ex:torch.stack([p[0][:,:9].float().mean(0) for p in ex]))
        for feature,n in [("map",463488),("peak",774848)]:
            c=cfg(feature)
            items=j.bind(rows,c)[:8]
            torch.manual_seed(42)
            m=j.frozen_init(c,host).train()
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),n)
            stats=j.batch(host,m,rows,items,c,0)
            self.assertTrue(all(v>0 for v in stats["norms"].values()))
            self.assertTrue(all(p.grad is None for p in m.parameters()))
            for mode in j.ACTIVE:
                m.zero_grad(set_to_none=True)
                stream=io.StringIO()
                a,b=j.batch(host,m,rows,items,dict(c,objective=mode),0,weights={k:.1 for k in j.FACTORS},audit=stream)
                self.assertEqual(stats["penalties"],b)
                self.assertAlmostEqual(stats["ce"],a)
                self.assertGreater(m.up.weight.grad.norm(),0)
                self.assertTrue(all(p.grad is None for p in m.base.parameters()))
                lines=list(map(json.loads,stream.getvalue().splitlines()))
                self.assertEqual([i for i,r in enumerate(lines) if r['pair'] is not None],[0,4])
