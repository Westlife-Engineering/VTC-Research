import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from lt.adaptive_pool import AdaptivePool, LAYOUTS, BUDGETS, MODES, _pack, _spatial
from lt.routes_merge import merge_slot


class TestAdaptivePool(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.z = torch.randn(256,3584)
        self.d = torch.rand(256).tolist()
        self.pair = SimpleNamespace(hw=(16,16),refs=({},),z=self.z.bfloat16(),wide=self.d)

    def test_uniform_origin_and_coverage(self):
        for layout in LAYOUTS:
            for k in BUDGETS:
                base = merge_slot(self.pair,layout,k)
                for mode in ("mean","post","learn"):
                    m = AdaptivePool(mode,.2)
                    s = m(self.pair,layout,k,audit=True)
                    self.assertEqual(s["z"].shape,(k,3584))
                    self.assertTrue(torch.equal(s["idx"],base["idx"]))
                    self.assertTrue(torch.equal(s["z"],base["z"]))
                    self.assertEqual(s["z"].dtype,torch.bfloat16)
                    self.assertEqual(s["sources"],base["sources"])
                    self.assertEqual(sorted(sum(s["sources"],[])),list(range(256)))
                    self.assertEqual(s["meta"]["selected_wide"],base["meta"]["selected_wide"])
                    self.assertEqual(s["meta"]["peaks"],s["idx"].tolist())
                    for peak,g,w in zip(s["idx"].tolist(),s["sources"],s["meta"]["source_weights"]):
                        self.assertIn(peak,g)
                        np.testing.assert_allclose(w,1/len(g),rtol=1e-6)
                    json.dumps(s["meta"],allow_nan=False)

    def test_fixed_ragged_matches_direct(self):
        self.pair.z = self.z
        for layout in LAYOUTS:
            m = AdaptivePool("fixed",.15)
            s = m(self.pair,layout,36,audit=True)
            rolled = m(self.pair,layout,36,control="roll",audit=True)
            for i,g in enumerate(s["sources"]):
                w = (torch.tensor(self.d)[g].double()/.15).softmax(0)
                torch.testing.assert_close(w,torch.tensor(s["meta"]["source_weights"][i]).double(),
                                           rtol=2e-6,atol=1e-7)
                direct = w @ self.z[g].double()
                torch.testing.assert_close(direct,s["z"][i].double(),rtol=1e-5,atol=2e-6)
                np.testing.assert_allclose(np.roll(w.numpy(),len(g)//2),
                                           rolled["meta"]["source_weights"][i],rtol=2e-6)
            mean = merge_slot(self.pair,layout,36)["z"]
            restored = m(self.pair,layout,36,"norm")["z"]
            only = m(self.pair,layout,36,"norm_only")["z"]
            torch.testing.assert_close(restored.norm(dim=1),mean.norm(dim=1))
            torch.testing.assert_close(only.norm(dim=1),s["z"].norm(dim=1))
            self.assertTrue(torch.equal(AdaptivePool("fixed",0.)(self.pair,layout,36)["z"],mean))

    def test_frozen_adapter_input_gradient(self):
        self.pair.z.requires_grad_(True)
        layer = torch.nn.Linear(3584,3).requires_grad_(False)
        for mode in MODES:
            m = AdaptivePool(mode,.2)
            self.assertEqual(sum(p.numel() for p in m.parameters()),3584 if mode in ("learn","post") else 0)
            if mode not in ("learn","post"):
                continue
            opt = torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=0.)
            baseline = merge_slot(self.pair,"merge_anchor",16)["z"]
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                out = m(self.pair,"merge_anchor",16)["z"]
                if step:
                    self.assertFalse(torch.equal(out,baseline))
                logits = layer(out.float())
                torch.nn.functional.cross_entropy(logits,torch.arange(16)%3).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
                if mode == "learn":
                    self.assertGreater(m.up.weight.grad.norm().item(),0.)
                    self.assertEqual(bool(m.down.weight.grad.norm()>0),bool(step))
                else:
                    self.assertGreater(m.gain.grad.norm().item(),0.)
                self.assertTrue(all(p.grad is None for p in layer.parameters()))
                self.assertIsNone(self.pair.z.grad)
                opt.step()

    def test_singleton_no_signal(self):
        for mode in ("learn","post"):
            m = AdaptivePool(mode,.1)
            with torch.no_grad():
                for p in m.parameters():
                    p.normal_(0,.1)
            slot = m(self.pair,"reserve_mean",64,audit=True)
            singleton = [i for i,g in enumerate(slot["sources"]) if len(g)==1]
            self.assertGreater(len(singleton),0)
            actual = slot["z"][singleton]
            self.assertTrue(torch.equal(actual,self.pair.z[slot["idx"][singleton]]))
            actual.float().sum().backward()
            self.assertTrue(all(torch.count_nonzero(p.grad)==0 for p in m.parameters()))

    def test_group_isolation_ties_and_padding(self):
        ids,valid,n = _pack([[1,2,3],[9],[17,18]])
        d = np.zeros(256)
        d[1:4] = [1.,1.,2.]
        d[9] = 100.
        f = _spatial(d,ids,valid,n,1.)
        np.testing.assert_array_equal(f[0,:,1],[-.5,-.5,1.])
        np.testing.assert_array_equal(f[0,:,2],[0.,-.5,1.])
        np.testing.assert_array_equal(f[1,0],[100.,0.,0.])
        np.testing.assert_array_equal(f[~valid],0.)
        m = AdaptivePool("learn",.1)
        torch.nn.init.normal_(m.up.weight,std=.05)
        a = m(self.pair,"merge_anchor",16)
        g = a["sources"][0]
        self.pair.z[g] *= -4
        b = m(self.pair,"merge_anchor",16)
        self.assertTrue(torch.equal(a["z"][1:],b["z"][1:]))
        self.assertFalse(torch.equal(a["z"][0],b["z"][0]))

    def test_invalid(self):
        for mode,temp in (("fixed",-1),("post",float("nan")),("bad",1)):
            with self.assertRaises(ValueError):
                AdaptivePool(mode,temp)
        m = AdaptivePool("learn",.2)
        for name,k in (("merge_mean",16),("reserve_peak",16),("merge_anchor",17)):
            with self.assertRaises(ValueError):
                m(self.pair,name,k)
        self.pair.refs = ({},{})
        with self.assertRaises(ValueError):
            m(self.pair,"merge_anchor",16)


if __name__ == "__main__":
    unittest.main()
