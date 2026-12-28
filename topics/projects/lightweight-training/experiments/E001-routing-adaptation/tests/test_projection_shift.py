"""Projection intervention, independent of checkpoint files and GPU."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from lt import projection_shift as ps


class ShiftTest(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(5)
        original={k:torch.randn(7, generator=g) for k in ps.tx.MAP+ps.tx.BASE+ps.tx.CONTENT}
        original["up.weight"]=torch.randn(7,3,generator=g)
        target={k:v if k in ps.tx.BASE else v+1. for k,v in original.items()}
        self.states=dict(E=original,L=target)
        self.stats=(torch.arange(7).float(),2.,-torch.arange(7).float())

    def test_sources_and_additivity(self):
        copy=deepcopy(self.states)
        versions={m:ps.intervene(self.states,m,self.stats) for m in ps.MODES}
        for model in versions.values():
            for k in ps.tx.BASE+ps.tx.CONTENT:
                self.assertTrue(torch.equal(model[k],copy["E"][k]))
        m,r=versions["mean"],versions["residual"]
        self.assertTrue(torch.equal(m["up.weight"],copy["E"]["up.weight"]))
        self.assertTrue(torch.equal(r["up.weight"],copy["L"]["up.weight"]))
        self.assertTrue(torch.allclose(m["up.bias"]+r["up.bias"],
                                       copy["E"]["up.bias"]+copy["L"]["up.bias"],atol=1e-6))
        self.assertTrue(all(torch.equal(copy[k][n],v) for k,w in self.states.items() for n,v in w.items()))

    def test_constant_and_scale(self):
        x=ps.intervene(self.states,"constant",self.stats)
        self.assertFalse(x["up.weight"].any())
        self.assertTrue(torch.equal(x["up.bias"],self.stats[-1]))
        y=ps.intervene(self.states,"scale",self.stats)
        for k in ("up.weight","up.bias"):
            self.assertTrue(torch.equal(y[k],self.states["E"][k]*2))

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError,"mode"):
            ps.intervene(self.states,"other",self.stats)
        for d,s in ((torch.ones(8),1.),(self.stats[0],float("nan"))):
            with self.assertRaisesRegex(ValueError,"dimensions"):
                ps.intervene(self.states,"mean",(d,s,self.stats[2]))
        self.states["L"]["base.up.bias"]=torch.zeros(7)
        with self.assertRaisesRegex(ValueError,"base changed"):
            ps.intervene(self.states,"residual",self.stats)

    def test_extra_option(self):
        with patch.object(ps,"config",return_value=dict(shift_mode="mean")):
            c={**ps.COMMON,**ps.tx.DEFAULTS,"shift_mode":"mean","unplanned":12}
            with self.assertRaisesRegex(ValueError,"extra V7d"):
                ps.validate(c)

    def test_transitions(self):
        rows=[dict(group_id=str(j),visibility=v) for j,v in enumerate(ps.ev.BASE*2)]
        arms=dict(EE=[1,0,0,0,1,0],LE=[0,1,0,1,1,0],mean=[1,1,1,0,1,0])
        with patch.object(ps.ev,"measure",side_effect=lambda r,a,c:
                          dict.fromkeys(ps.ev.COLS,a[int(r["group_id"])])):
            items=list(ps.paired("dev1",rows,arms))
        rec,=[r for r in items if r["base"]=="EE" and r["arm"]=="mean"
              and r["subset"]=="all" and r["metric"]=="valid"]
        self.assertEqual((rec["before"],rec["after"],rec["up"],rec["down"]),(2,4,2,0))
        self.assertAlmostEqual(rec["delta"],1./3.)

