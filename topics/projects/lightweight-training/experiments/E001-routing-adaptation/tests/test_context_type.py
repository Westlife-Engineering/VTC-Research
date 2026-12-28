"""CPU controls for B6 context features, directional support and label isolation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lt import context_type as ct
from lt.routes import Routes


def sample():
    generator = torch.Generator().manual_seed(129)
    def image():
        return dict(hw=(16,16),z=torch.randn(256,3584,generator=generator).bfloat16(),
                    h16=torch.randn(256,4,1280,generator=generator).bfloat16())
    pair = Routes(image(),[image()])
    return pair,pair.route("wide",64)


class ContextType(unittest.TestCase):
    def test_neighbors_without_center(self):
        grid = ct._grid(torch.device("cpu"))
        self.assertEqual(grid[:,0].tolist(),[-1,-1,-1,-1,1,-1,2,3])
        self.assertEqual(grid[:,3].tolist(),[0,1,4,2,6,64,65,68])
        sim = torch.eye(1024)
        patch = torch.tensor([0,3,511,1023])
        ids,weight = ct._ring(sim,patch,grid)
        self.assertTrue(torch.equal(ids[:,0],patch))
        self.assertTrue(torch.allclose(weight.sum(1),torch.ones(4)))
        # One target at a time. Altering all direct matches cannot affect that target's donors.
        for i,at in enumerate(patch):
            changed = sim.clone()
            changed[at] = torch.rand(1024)
            a,b = ct._ring(changed,at[None],grid)
            self.assertTrue(torch.equal(a[0],ids[i]) and torch.equal(b[0],weight[i]))

    def test_geometry_and_values(self):
        p,s = sample()
        idx = s["idx"].clone()
        z = s["z"].clone()
        c = {name:ct.content(p,s,name) for name in ct.FEATURES}
        base = c["ctx_peak"]
        gate = base[:,0]
        self.assertEqual(base.shape,(64,1281))
        self.assertEqual(c["ctx_merger"].shape,(64,3585))
        self.assertTrue(torch.equal(s["idx"],idx) and torch.equal(s["z"],z))
        self.assertTrue(torch.isfinite(torch.cat([a.flatten() for a in c.values()])).all())
        self.assertEqual(gate.max(),1)
        self.assertTrue(torch.equal(c["ctx_gate_roll"][:,0],gate.roll(32)))
        self.assertTrue(torch.equal(c["ctx_rolled"][:,1:],base[:,1:].roll(32,0)))
        self.assertTrue(torch.equal(c["ctx_uniform"][:,1:],base[:,1:]))
        self.assertAlmostEqual(float(c["ctx_uniform"][:,0].mean()),float(gate.mean()),places=6)
        for key,extra in c.items():
            if key not in ("ctx_uniform","ctx_gate_roll"):
                self.assertTrue(torch.equal(extra[:,0],gate))
        q = torch.nn.functional.normalize(p.q["h16"][idx].float(),dim=2)
        ref = torch.nn.functional.normalize(p.refs[0]["h16"].flatten(0,1).float(),dim=1)
        child = (q@ref.T).amax(2).argmin(1)
        expected = q[torch.arange(len(q)),child]
        self.assertTrue(torch.allclose(base[:,1:],expected*1280**.5,atol=1e-6))
        a,b = [c[k] for k in ("ctx_gate_roll","ctx_rolled")]
        self.assertTrue(torch.allclose(a[:,0]@a[:,1:],b[:,0]@b[:,1:],atol=1e-5))

    def test_intervention(self):
        p,s = sample()
        s["meta"]["evidence"] = "ctx_peak"
        x = torch.cat((torch.randn(64,8),ct.content(p,s,"ctx_peak")),1)
        s["extra"] = x.clone()
        for policy in ("gate_roll","vector_roll","both_roll","off","uniform"):
            out = ct.perturb(s,policy)
            t = out["extra"]
            self.assertTrue(torch.equal(x[:,:8],t[:,:8]) and torch.equal(s["extra"],x))
            self.assertNotIn("context_control",s["meta"])
            self.assertTrue(torch.equal(x[:,9:].roll(32 if policy in ("vector_roll","both_roll") else 0,0),t[:,9:]))
            if policy=="off":
                self.assertEqual(float(t[:,8].sum()),0.)
            else:
                self.assertAlmostEqual(float(t[:,8].sum()),float(x[:,8].sum()),places=4)

    def test_fit_isolation(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(48,23))
        y = rng.integers(0,8,size=48)
        fold = np.arange(48)%4
        for balanced in (True,False):
            out = ct.fit_predict(x,y,fold,balanced)
            alt = np.where(fold==1,(y+2)%8,y)
            changed = ct.fit_predict(x,alt,fold,balanced)
            np.testing.assert_array_equal(out[fold==1],changed[fold==1])
            sel = fold!=1
            h = ct._fit_head(x[sel],y[sel],fold[sel],"balanced" if balanced else "ridge")
            np.testing.assert_allclose(out[~sel],x[~sel]@h[:-1]+h[-1],atol=1e-12)
        matching = ct._fit_head(x,y,np.arange(len(x)),"within")
        plain = ct._fit_head(x,y,np.arange(len(x)),"ridge")
        np.testing.assert_allclose(matching,plain,atol=1e-12)

    def test_projection(self):
        from lt.locks import digest
        p,s = sample()
        x = ct.content(p,s,"ctx_peak")
        h = torch.randn(1281,8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.npz"
            np.savez(path,classes=ct.TYPES,role=ct.SHA["route"],n=384,ridge=h.numpy())
            with self.assertRaises(ValueError):
                ct.load_head(path,"bad")
            h = ct.load_head(path,digest(path))
            out = ct.project(x,h)
        self.assertTrue(torch.equal(out[:,0],x[:,0]))
        self.assertEqual(out.shape,(64,9))
        w = x[:,0]/x[:,0].sum()
        expected = ((w@x[:,1:])/1280**.5)@h[:-1]+h[-1]
        self.assertTrue(torch.allclose(w@out[:,1:],expected,atol=1e-5))

    def test_matched_pairs(self):
        rows = [dict(category="x",camera=c,mask_pixels=n) for c,n in
                (("A",10),("A",20),("A",41),("B",18))]
        y = np.arange(4)
        i,j = ct._pairs(rows,y,2.)
        self.assertEqual((i.tolist(),j.tolist()),([0],[1]))
        for score,value in ((np.eye(4),1.),(-np.eye(4),0.),(np.zeros((4,4)),.5)):
            np.testing.assert_array_equal(ct.assignment(score+np.arange(4),y,i,j),[value])


if __name__=="__main__":
    unittest.main()
