import unittest

import torch

from crossdensity.content import versions
from crossdensity.compare import measure
from crossdensity.layout import cells,plan,pieces,radius


def box(*b):
    return dict(width=120,height=120,gt_boxes=b)


class TestDensity(unittest.TestCase):
    def setUp(self):
        self.a=box([0,0,5,5],[0,0,7,7])
        self.b=box([115,116,120,120])
        self.z=plan([self.a,self.b],"test")

    def test_layout(self):
        other=plan([self.b,self.a],"test")
        for name in ("hot","cold","coarse"):
            self.assertEqual(self.z[name],other[name])
        self.assertEqual(self.z["hot_frac"],[1.,1.])
        self.assertTrue(self.z["clean"])
        self.assertEqual(cells([143]),[550,551,574,575])
        self.assertEqual(radius(0),radius(143))

    def test_dense_boxes(self):
        a=box([0,0,120,120])
        p=plan([a,a],"dense")
        self.assertFalse(p["clean"])
        for side in ("hot","cold"):
            s=pieces(p,side)
            self.assertEqual(sorted(len(z) for z,k in s),[1]*48+[4]*84+[16]*12)
            self.assertEqual(sorted(i for z,k in s for i in z),list(range(576)))

    def test_content(self):
        v=torch.arange(576,dtype=torch.float16).reshape(576,1)
        out={name:(x,ix) for name,x,ix in versions(v,self.z)}
        self.assertEqual(out["mean"][0][0].item(),12.5)
        for region in ("hot","cold"):
            f,a=out[region+".detail"]
            r,b=out[region+".repeat"]
            self.assertTrue(torch.equal(a,b))
            self.assertEqual((f!=r).sum(),48)
            for i,(rows,k) in enumerate(pieces(self.z,region)):
                self.assertEqual(f[i].item(),v[rows].float().mean().item())
                if k is not None:
                    self.assertEqual(r[i].item(),out["mean"][0][k].item())

    def test_order_and_margins(self):
        views=[dict(targets=list(s),options=[1,2,3,4]) for s in ("AB","BA")]
        tokens=[5,6,7,8,9]
        a=dict(scores=[[5,0,6,0],[0,4,0,0]],top=[7,6],mass=[1,1])
        b=dict(scores=[[2,1,0,0],[3,0,0,0]],top=[5,99],mass=[1,0])
        u=measure(views,[a,b],tokens)
        self.assertEqual(u["evidence"],2.75)
        self.assertEqual(u["sepboth"],1)
        self.assertEqual(u["robust"],0)
        self.assertEqual(u["strict"],2)
        self.assertEqual(u["hits"],1)
        self.assertEqual(u["valid"],3)
        self.assertEqual(measure(views,[b,a],tokens)["evidence"],-2.75)

    def test_tie(self):
        views=[dict(targets=list(s),options=[1,2,3,4]) for s in ("AB","BA")]
        a=dict(scores=[[4,4,1,1]]*2,top=[5,5],mass=[1,1])
        b=measure(views,[a,a],[5,6,7,8,9])
        self.assertEqual(b["ties"],2)
        self.assertEqual(b["sepboth"],0)
        self.assertEqual(b["hits"],2)
        self.assertEqual(b["strict"],0)


class TestPosition(unittest.TestCase):
    def test_anchors(self):
        from crossdensity.positions import positions
        x=positions("mean",32,105)
        self.assertEqual(x[32:32+144].tolist(),[32+cells([i])[0] for i in range(144)])
        y=positions("linear",32,105)
        self.assertEqual(x[[32,175]].tolist(),y[[32,175]].tolist())
        self.assertNotEqual(x.tolist(),y.tolist())

    def test_relation(self):
        from crossdensity.positions import ARMS,positions
        import numpy as np
        for a,b in ((1,2),(32,107)):
            pos={k:positions(k,a,b) for k in ARMS}
            self.assertTrue(np.array_equal(pos["shift_all"]-432,pos["tight_mean"]))
            self.assertTrue(np.array_equal(pos["shift_all"][a:],pos["right"][a:]))
            self.assertTrue(np.array_equal(pos["left"][:144+a],pos["tight_mean"][:144+a]))
            self.assertTrue(np.array_equal(pos["tight_mean"],np.arange(144+b)))
            for name in ("left","middle","right","linear"):
                self.assertTrue(np.array_equal(pos[name][144+a:],pos["mean"][144+a:]))
                self.assertTrue(np.array_equal(pos[name][:a],pos["mean"][:a]))
