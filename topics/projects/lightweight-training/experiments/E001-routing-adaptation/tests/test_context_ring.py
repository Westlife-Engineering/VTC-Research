"""Independent enumeration of B6r spatial permutations on interiors and borders."""
import unittest
import torch
from lt import context_type as ct
from lt.learn import inputs
from lt.routes import Routes


class ContextRing(unittest.TestCase):
    def test_edges(self):
        gen=torch.Generator().manual_seed(42)
        sim=torch.rand((1024,1024),generator=gen,dtype=torch.float64)
        grid=ct._grid(sim.device)
        child=torch.tensor([0,1,3,513,608,1022,1023])
        for mode in ("aligned","reverse","unordered"):
            ids,weights=ct._ring(sim,child,grid,ordering=mode)
            for at,chosen,w in zip(child,ids,weights,strict=True):
                ok=grid[:,at]>=0
                ref=grid[ok]
                src=grid[:,at][ok]
                value=sim[src][:,ref.clamp_min(0)]
                if mode=="unordered":
                    score=value.mean((0,1))
                else:
                    a=torch.arange(len(src))
                    score=value[a,a.flip(0) if mode=="reverse" else a].mean(0)
                score[(ref<0).any(0)]=-torch.inf
                top=score.argsort(descending=True,stable=True)[:4]
                self.assertTrue(torch.equal(top,chosen))
                self.assertTrue(torch.allclose(w,(20*score[top]).softmax(0),rtol=1e-9,atol=1e-10))
                # The actual center must be absent from every query neighborhood.
                copy=sim.clone()
                copy[at]=1e4
                other,other_w=ct._ring(copy,at[None],grid,ordering=mode)
                self.assertTrue(torch.equal(other[0],chosen))
                self.assertTrue(torch.allclose(w,other_w[0]))

    def test_frozen_source(self):
        gen=torch.Generator().manual_seed(2026)
        def features():
            return dict(hw=(16,16),z=torch.randn(256,3584,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,1280,generator=gen).bfloat16())
        routes=Routes(features(),[features()])
        cfg=dict(action="eval",feature="ctx_ring",ref_k=[16])
        ref,baseline=inputs(routes,"wide",64,cfg)
        for key in ("near","wrong","local","unordered","reverse","normal"):
            variant="ctx_"+key
            rr,q=inputs(routes,"wide",64,dict(cfg,context_source=variant))
            _,trained=inputs(routes,"wide",64,dict(cfg,feature=variant))
            self.assertEqual(q["meta"]["evidence"],"ctx_ring")
            self.assertEqual(q["meta"]["context_source"],variant)
            self.assertTrue(torch.equal(rr["z"],ref["z"]))
            self.assertTrue(torch.equal(q["idx"],baseline["idx"]))
            self.assertTrue(torch.equal(q["z"],baseline["z"]))
            self.assertTrue(torch.equal(q["extra"][:,:9],baseline["extra"][:,:9]))
            self.assertTrue(torch.equal(q["extra"],trained["extra"]))
            self.assertFalse(torch.equal(q["extra"],baseline["extra"]))
        for change in [dict(context_control="off"),dict(action="train"),dict(feature="ctx_near")]:
            with self.assertRaises(AssertionError):
                inputs(routes,"wide",64,dict(cfg,context_source="ctx_near")|change)

