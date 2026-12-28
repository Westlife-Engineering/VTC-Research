import os
import unittest

import numpy as np
import torch

from lt import coordinate_probe as cp, coordinate_probe_heads as package
from lt import coordinate_probe_replay as replay, coordinate_probe_score as score
from lt.locks import ROOT

OUT=ROOT/"scores/coordinate-probe-f8f9ee3b-045b-4292-8fa3-01811ec38cd2"
SHA="a8c3d4b379ea47d86195f7448bfffad4972c3844b6a618d16f3ea1b33dc4777a"


class Coordinates(unittest.TestCase):
    def test_geometry(self):
        for n in (8,16):
            p=cp.coordinates(n)
            self.assertTrue(np.array_equal(p["G"],(p["L"]+p["B"])/2))
            np.testing.assert_array_equal(p["G"][np.arange(n*n)^(n*n//2+n//2)],p["swap"])
            self.assertEqual(p["inner"].sum(),(n-4)**2)
            self.assertTrue((p["R"]<0).all())
        a=cp.coordinates(16)["G"].reshape(8,2,8,2,2).mean((1,3))
        np.testing.assert_array_equal(a.reshape(-1,2),cp.coordinates(8)["G"])

    def test_sample(self):
        ids=cp.sample(["one"]*32+["two"]*32)
        for v in (ids[:32],ids[32:]):
            np.testing.assert_array_equal(np.sort(v.ravel()),np.arange(1024))
            for row in v:
                self.assertEqual(len(set(row//4)),32)
                np.testing.assert_array_equal(np.bincount((row//512)*2+(row//32)%2),[8]*4)
        with self.assertRaises(ValueError):
            cp.sample(["bad"]*31)

    def test_no_leakage(self):
        g=torch.Generator().manual_seed(98)
        xx=[cp.design(torch.randn(33,9,generator=g)).double() for _ in range(4)]
        yy=[torch.randn(33,2,generator=g,dtype=torch.float64) for _ in xx]
        x=torch.cat(xx[1:])
        y=torch.cat(yy[1:])
        independent=torch.linalg.lstsq(torch.cat([x,torch.eye(10,dtype=x.dtype)[:-1]]),
                                       torch.cat([y,y.new_zeros(9,2)])).solution
        xx[0].fill_(float("nan"))
        actual=cp.fit([a.T@a for a in xx],[a.T@b for a,b in zip(xx,yy)],0)
        torch.testing.assert_close(actual,independent,atol=1e-12,rtol=0)

    def test_directions(self):
        gen=np.random.default_rng(77)
        h=gen.normal(size=(13,2))
        d=package.directions(h,gen.normal(size=(256,12)))
        np.testing.assert_allclose(d["weight"].T@d["dual"],np.eye(2),atol=1e-12)
        np.testing.assert_allclose(d["contrast_B"],2*d["slope_B"],atol=1e-12)
        np.testing.assert_array_equal(d["contrast_G"],d["contrast_B"])

    def test_folded_targets(self):
        c=cp.coordinates(16)
        ideal=np.stack([c["G"],c["L"]])[None]
        for interior in [False,True]:
            a,b,d=score.metrics(ideal,16,interior)
            self.assertEqual(a["G_mse"].item(),0.)
            self.assertEqual(b["L_mse"].item(),0.)
            self.assertEqual(b["G_quad"].item(),.25)
            self.assertEqual(a["B_slope"].item(),.5)
            self.assertEqual(b["L_slope"].item(),1.)
            self.assertEqual(d["folded_shift"].item(),1.)
        child=np.tile([[-1,-1],[1,-1],[-1,1],[1,1]],(256,1))
        raw=np.concatenate([ideal.repeat(4,axis=2),np.broadcast_to(child,(1,2,1024,2))],axis=3)
        a,b,_=score.metrics(raw,16,True)
        self.assertEqual(a["child_quad"].item(),1.)
        self.assertEqual(b["child_quad"].item(),1.)

    @unittest.skipUnless(os.environ.get("PROBE_LOCAL")=="1","requires local locked CPU cache")
    def test_package_replay(self):
        cp.cpu()
        path=OUT/"coordinate_heads.npz"
        with self.assertRaises(ValueError):
            package.load_head(path,"0"*64)
        with np.load(OUT/"heads.npz") as src:
            for name in package.NAMES:
                for fold in (None,0,1,2,3):
                    d=package.load_head(path,SHA,name,fold)
                    np.testing.assert_allclose(d["unit_mean"]@d["weight"]+d["bias"],0.,atol=1e-10)
                    if fold is not None:
                        np.testing.assert_array_equal(d["weight"],src[f"{name}{fold}"][:-1])
                        np.testing.assert_array_equal(d["bias"],src[f"{name}{fold}"][-1])
        rows,cache,_=replay.registered()
        which=cp.folds(rows)
        with np.load(OUT/"coords.npz") as results:
            for i in [0,191,192,383]:
                row=rows[i]
                for m,mode in enumerate(("whole","tile")):
                    data=replay.features(row,mode,cache[row["view_id"]])
                    pooled=data["z"].reshape(8,2,8,2,-1).float().mean((1,3)).bfloat16().reshape(64,-1)
                    for key,x in (("z",data["z"]),("h16",data["h16"].flatten(0,1)),("pool",pooled)):
                        d=package.load_head(path,SHA,"z" if key=="pool" else key,int(which[i]))
                        unit=x.float()/x.float().norm(dim=-1,keepdim=True)
                        expected=unit.numpy().astype(float)@d["weight"]+d["bias"]
                        np.testing.assert_allclose(expected,results[key][i,m],atol=1e-11,rtol=0)


if __name__=="__main__":
    unittest.main()
