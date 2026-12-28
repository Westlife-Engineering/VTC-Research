"""B6p. No changes to the original gate, feature source or map during calibration."""
import unittest

import numpy as np
import torch

from lt import type_signal as ts
from lt.routes import Routes


class TypeSignal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(42)
        def image():
            return dict(hw=(16,16),z=torch.randn(256,3584,generator=gen).bfloat16(),
                        h16=torch.randn(256,4,1280,generator=gen).bfloat16())
        cls.pair = Routes(image(),[image()])
        cls.slot = cls.pair.route("wide",64)
        cls.base = ts.ctx.content(cls.pair,cls.slot,"ctx_peak")

    def test_exposure(self):
        self.assertEqual(len(set(ts.FEATURES)),8)
        for f in ts.FEATURES:
            c = ts.config(f)
            self.assertEqual((c["images"],c["selection"],c["k"]),(384,"route-visible",64))
            self.assertEqual(c["type_labels"],0 if f in ("b6p_pca","b6p_random") else 384)
            self.assertEqual(c["head_sha256"],ts.SHA)
        with self.assertRaises(ValueError):
            ts._read(ts.PATH,"invalid")
        with self.assertRaises(ValueError):
            ts.config("b6p_missing")

    def test_directions(self):
        x = np.random.default_rng(15).normal(size=(30,20))
        pca,random,share = ts.bases(x)
        self.assertGreater(share,.5)
        for w in (pca,random):
            np.testing.assert_allclose(w.T@w,np.eye(8),atol=1e-12)
        self.assertGreater(np.var(x@pca,0).sum(),np.var(x@random,0).sum())
        np.testing.assert_allclose(ts.bases(x*0.1)[1],random)

    def test_permutation(self):
        products = np.arange(24).repeat(16)
        y = np.random.default_rng(14).integers(0,8,len(products))
        for mode in ("product","shuffle"):
            order = ts.permutation(products,mode)
            np.testing.assert_array_equal(order,ts.permutation(products,mode))
            result = ts._audit_permutation(y,products,order)
            self.assertGreater(result["labels_changed"],192)
            self.assertEqual(result["products_histogram_changed"]==0,mode=="product")
            self.assertEqual(result["same_product"]==len(y),mode=="product")

    def test_one_shared_scale(self):
        x = np.random.default_rng(42).normal(size=(10,64,8))*np.arange(1,9)+np.arange(8)
        mu,rms = ts.calibrate(x)
        v = (x-mu)/rms
        self.assertTrue(np.isscalar(rms))
        np.testing.assert_allclose(v.mean((0,1)),0,atol=1e-12)
        self.assertAlmostEqual(np.mean(v**2),1.)
        self.assertGreater(np.std(np.mean(v**2,axis=(1,2))),0.)
        with self.assertRaises(ValueError):
            ts.calibrate(np.ones((30,8)))

    def test_fixed_gate_and_vectors(self):
        p = self.pair
        for f in ts.FEATURES:
            slot = p.route("wide",64)
            slot["extra"] = torch.randn(64,8)
            prior = slot["extra"].clone()
            x = ts.content(p,slot,f)
            self.assertTrue(torch.equal(slot["idx"],self.slot["idx"]))
            self.assertTrue(torch.equal(slot["z"],self.slot["z"]))
            self.assertTrue(torch.equal(slot["extra"],prior))
            self.assertEqual(slot["meta"]["type_signal"],ts.config(f))
            self.assertEqual(x.shape,(64,9))
            self.assertTrue(torch.equal(x[:,0],self.base[:,0]))
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(bool((x[:,1:]==x[0,1:]).all()),f=="b6p_global")
        with self.assertRaises(ValueError):
            ts.content(p,p.route("wide",16),"b6p_ridge")
        with self.assertRaises(ValueError):
            ts.content(p,self.slot,"b6p_ridge","unknown")

    def test_global_reconstruction(self):
        bank = ts._read(ts.PATH,ts.SHA)
        a = ts._signal(self.base,"balanced",bank["balanced"])
        b = ts._signal(self.base,"global",bank["global"])
        def undo(t,coef):
            return t[:,1:]*coef[-1]+coef[-2]
        w = a[:,0]/a[:,0].sum()
        raw = w@undo(a,bank["balanced"])
        self.assertTrue(torch.allclose(undo(b,bank["global"]),raw.expand(64,-1),atol=2e-6))
        ref = ts.ctx.load_head(ts.SOURCE/"heads.npz",ts.SOURCE_SHA,"balanced")
        self.assertTrue(torch.equal(ref[:-1],bank["balanced"][:-2]))

    def test_independent_interventions(self):
        for name,m in ts._read(ts.PATH,ts.SHA).items():
            x = ts._signal(self.base,name,m)
            for c in ts.CONTROLS:
                y = ts._signal(self.base,name,m,c)
                g = x[:,0]
                if c=="uniform":
                    g = g.mean().expand_as(g)
                elif c=="off":
                    g = torch.zeros_like(g)
                elif c in ("gate_roll","both_roll"):
                    g = g.roll(32,0)
                self.assertTrue(torch.equal(y[:,0],g))
                shift = 32 if c in ("both_roll","vector_roll") else 0
                self.assertTrue(torch.equal(y[:,1:],x[:,1:].roll(shift,0)))


if __name__=="__main__":
    unittest.main()
