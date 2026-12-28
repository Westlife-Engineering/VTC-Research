"""Regression cases for A13d, never reading any development prediction."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import specialist_blend as sb


class Blend(unittest.TestCase):
    def test_overflow_and_bias(self):
        maximum=torch.finfo(torch.float32).max
        a={"weight":torch.tensor([maximum,maximum]),"bias":torch.tensor([-3.])}
        b={"weight":torch.tensor([maximum,-maximum]),"bias":torch.tensor([5.])}
        r=sb.midpoint(a,b)
        self.assertTrue(torch.equal(r["weight"],torch.tensor([maximum,0.])))
        self.assertEqual(r["bias"].item(),1.)
        self.assertEqual(a["bias"].item(),-3.)
        self.assertTrue(torch.equal(sb.midpoint(b,a)["weight"],r["weight"]))

    def test_malformed(self):
        a={"x":torch.ones(1)}
        for b in ({"z":torch.ones(1)},{"x":torch.ones(2)},{"x":torch.ones(1).double()},
                  {"x":torch.tensor([float("nan")])}):
            with self.assertRaises(ValueError):
                sb.midpoint(a,b)

    def test_source_receipts(self):
        with self.assertRaises(ValueError):
            sb.label("m128","base")
        with self.assertRaises(ValueError):
            sb.label("m512","chosen")

    def test_config(self):
        parents={r:dict(run=r,init="path/"+r,sha256="f"*64) for r in ("wide","div")}
        info=dict(weights="0"*64,**parents)
        j=sb.job("m512","base",info)
        with patch.object(sb,"build",return_value=(None,info)),patch.dict(sb.sr.MANIFESTS,{},clear=True):
            c=dict(sb.st.COMMON,**sb.COMMON,**j,seed=42,manifests={},soft_limit=1580,
                   commit="test",source_dir="x",source_hash="y")
            self.assertEqual(sb.validate(c)[1],info)
            for k,v in (("k",64),("micro_eval",1),("routes",["wide"]),("action","train"),
                        ("parents",["wide"]),("panels",["dev3b"]),("mode","slow"),
                        ("extra",True),("blend",dict(info,weights="a"*64))):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    sb.validate(dict(deepcopy(c),**{k:v}))

    def test_role_gate(self):
        with self.assertRaises(ValueError):
            sb.evaluate(None,[dict(role="train",support_role="bank")]*384,{},Path("."),0)

    def test_initializer_and_restore(self):
        m=torch.nn.Linear(2,2).eval().requires_grad_(False)
        host=SimpleNamespace(device="cpu",hits=768,writes=0)
        rows=[dict(role="design",support_role="bank")]*384
        info=dict(weights=sb.learn.model_hash(m))
        initial=sb.learn.frozen_init
        def evaluate(h,rs,c,out,start):
            self.assertIs(sb.learn.frozen_init(c,h),m)
            return dict(complete=True,processed=len(rs),weights=sb.learn.model_hash(m))
        with patch.object(sb,"validate",return_value=(m,info)),patch.object(sb.learn,"evaluate",evaluate):
            out=sb.evaluate(host,rows,{"init":"test"},Path("."),1)
            self.assertEqual(out["blend"],info)
            self.assertIs(sb.learn.frozen_init,initial)
        with patch.object(sb,"validate",return_value=(m,info)),patch.object(sb.learn,"evaluate",side_effect=ValueError):
            with self.assertRaises(ValueError):
                sb.evaluate(host,rows,{"init":"test"},Path("."),1)
            self.assertIs(sb.learn.frozen_init,initial)
