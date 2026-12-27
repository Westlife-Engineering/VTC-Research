"""Synthetic identities for NU03–04, NX01 and NZ01. No dataset or model needed."""
import unittest

import numpy as np
import torch

from learnmerge.exchange_score import components
from learnmerge.commonshift import mark,mix
from reallocateqa.plan import pieces
from surround.measure import coarse,variants
from surround.score import effects
from transplant.measure import CODES,codes
from transplant.score import signs,swap


class FactorTest(unittest.TestCase):
    def test_same_shift(self):
        rng = np.random.default_rng(1)
        p = rng.standard_normal((2,2,5))
        common = rng.standard_normal((1,2,5))
        sep = rng.standard_normal((1,2,5))
        sep = np.concatenate([sep,-sep])
        q = p+common+sep
        d = components(p,q)
        self.assertAlmostEqual(d["state"],d["common"]+d["change"])
        self.assertAlmostEqual(components(p,p+common)["change"],0)
        self.assertAlmostEqual(components(p,p+sep)["common"],0)
        a = mix(p,q)
        np.testing.assert_allclose(a["offset"],p+common)
        np.testing.assert_allclose(a["difference"],p+sep)
        self.assertEqual(mark(np.ones_like(p),np.zeros((2,2),int))["hit"],0)

    def test_walsh(self):
        d = {}
        for k in CODES:
            o,m,r = [dict(A=1,B=-1,**{"0":0})[c] for c in k]
            d[k] = 10+o+2*m+3*r+4*o*m*r-r*r*o
            self.assertEqual(swap(swap(k)),k)
        vals = signs(d)
        self.assertEqual(vals["source"],7)
        self.assertEqual(vals["block"],5)
        self.assertEqual(vals["unsigned"],-1)
        self.assertEqual(vals["gain"],6)
        self.assertEqual(vals["mean_move"],6)

    @staticmethod
    def inputs():
        gen = torch.Generator().manual_seed(400)
        a,b = [torch.randn((196,5),generator=gen).half() for _ in range(2)]
        layout = dict(hot=[35,36,39,46],coarse=[[k,k+1,k+7,k+8] for k in (0,2,4,14)])
        return a,b,layout

    def test_site(self):
        x,y,z = self.inputs()
        d,ids,area = codes(x,y,z,"hot")
        self.assertEqual(len(d),12)
        self.assertEqual(len(ids),49)
        self.assertEqual(len(set(ids.tolist())),49)
        spans = pieces(z,"hot")
        for j,(s,block) in enumerate(spans):
            self.assertEqual(len(s),area[j].item())
            if len(s)==1:
                self.assertTrue(torch.equal(d["ABB"][j],y[s[0]]))
                mu,nu = [v[block].float().mean(0) for v in (x,y)]
                self.assertTrue(torch.equal(d["AA0"][j],mu.half()))
                self.assertTrue(torch.equal(d["AAB"][j],(mu+(y[s[0]].float()-nu)).half()))
            else:
                self.assertTrue(torch.equal(d["ABB"][j],d["AAA"][j]))

    def test_projected_split(self):
        x,y,z = self.inputs()
        m = {k:([48-i for i in a] if k=="hot" else [sorted(48-i for i in g) for g in a])
             for k,a in z.items()}
        scores = torch.arange(196).float()
        out = variants(x,y,scores,dict(own=z,mirror=m))
        q,ix = out["own.detail"]
        r,ir = out["own.normal"]
        self.assertTrue(torch.equal(ix,ir))
        near = torch.isin(ix,out["near"][1])
        self.assertEqual(near.sum(),16)
        self.assertTrue(torch.equal(out["qr"][0],torch.where(near[:,None],q,r)))
        self.assertTrue(torch.equal(out["rq"][0],torch.where(near[:,None],r,q)))
        self.assertTrue(torch.equal(out["outer"][0],q[~near]))
        self.assertTrue(torch.equal(out["peak"][0],x[-16:]))
        self.assertEqual(sorted(k for g in coarse() for k in g),list(range(196)))

    def test_double_difference(self):
        r = effects(dict(qq=8,qr=4,rq=1,rr=2))
        self.assertEqual(r["interaction"],5)
        self.assertEqual(r["local"],4.5)
        self.assertEqual(r["outer"],1.5)
        self.assertEqual(r["total"],6)


if __name__=="__main__":
    unittest.main()
