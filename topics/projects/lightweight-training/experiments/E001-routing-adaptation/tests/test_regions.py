import unittest

import numpy as np
import torch

from lt.routes import Routes
from lt.regions import _grid, _select, region_parts
from lt.regions_challenge import _balanced
from lt.regions_compact import region_vectors
from lt.regions_probe import attention, fit_heads, labels, predict, _ridge
from lt.regions_score import _within


class RegionsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @staticmethod
    def one():
        return {"z":torch.randn(256,11,dtype=torch.bfloat16),
                "h16":torch.randn(256,4,13,dtype=torch.bfloat16),"hw":(16,16)}

    def test_grid_order(self):
        grid = _grid("cpu")
        self.assertEqual(grid[:,0].tolist(), [0,32,512,544])
        self.assertEqual(grid.flatten().sort().values.tolist(), list(range(1024)))
        d = torch.ones(1024)
        idx, w = _select(d,grid)
        self.assertTrue(torch.equal(idx,grid[:, :16]))
        self.assertTrue(torch.all(w==1/16))
        d[0] += 1
        _, w = _select(d,grid)
        self.assertEqual(w[0,0].item(),1.)

    def test_anchor_and_child(self):
        a,b = self.one(),self.one()
        a["h16"].zero_()
        a["h16"][:,:,0] = 1
        b["h16"] = a["h16"].clone()
        targets = [33,58,146,237]
        for j,cell in enumerate(targets):
            a["h16"][cell,j,0] = -1
        out,cells,children = region_vectors(Routes(a,[b]))
        self.assertEqual(cells.tolist(),targets)
        self.assertEqual(children.tolist(),[0,1,2,3])
        self.assertEqual(out.dtype,torch.float32)
        self.assertTrue((out[:,0]==2).all() and (out[:,1]==-1).all())
        a["h16"].copy_(b["h16"])
        _,cells,children = region_vectors(Routes(a,[b]))
        self.assertEqual(cells.tolist(),[0,8,128,136])
        self.assertEqual(children.tolist(),[0]*4)

    def test_only_inputs_and_replay(self):
        a,b = self.one(),self.one()
        pair = Routes(a,[b])
        parts = region_parts(pair)
        feat,_,_ = region_vectors(pair)
        self.assertTrue(torch.equal(feat,torch.cat((parts["peak"],parts["h_peak"]),dim=1)))
        self.assertTrue(all(torch.isfinite(x).all() for x in parts.values()))
        a["z"].zero_()
        b["h16"] = b["h16"].flip(0)
        self.assertTrue(torch.equal(feat,region_vectors(pair)[0]))
        for refs in ([],[b,b]):
            with self.assertRaises(ValueError):
                region_vectors(Routes(a,refs))

    def test_no_label_context(self):
        questions = {k:{"semantic_answer":v} for k,v in zip(("vis","type","loc"),("Yes","AK","upper-right"))}
        self.assertEqual(labels([dict(questions=questions)]).tolist(),[[1,0,1]])
        questions["vis"]["semantic_answer"]="No"
        with self.assertRaises(ValueError):
            labels([dict(questions=questions)])

    def test_holdout_cannot_change_affine_heads(self):
        data = dict(peak=torch.rand(16,4,1),shape=torch.rand(16,4,17),h_peak=torch.rand(16,4,13))
        y = torch.stack((torch.arange(16)%2,torch.arange(16)%8,torch.arange(16)%4),dim=1)
        train = torch.arange(16)<12
        first = fit_heads(data,y,train,"h_peak")
        original = predict(data,"h_peak",first)
        for v in data.values():
            v[~train] += 10
        y[~train] = torch.tensor([0,-1,-1])
        other = fit_heads(data,y,train,"h_peak")
        self.assertTrue(all(torch.equal(x,z) for k in first for x,z in zip(first[k],other[k])))
        self.assertTrue(torch.equal(original[train],predict(data,"h_peak",other)[train]))
        self.assertTrue(torch.allclose(attention(data["peak"]).sum(1), torch.ones(16,1)))

    def test_uniform_class_reweighting(self):
        x = {"x":torch.randn(10,6)}
        y = torch.eye(4)[torch.arange(10)%4]
        keep = torch.arange(10)<8
        coef,bias = _ridge(x,y,keep,1.)
        direct = x["x"].double() @ coef+bias
        torch.testing.assert_close(direct,_balanced(x,y,keep))

    def test_stratified_chance(self):
        p = np.array([0,1,1,1])
        y = np.array([1,1,1,-1])
        e = _within(p,y,np.array([0,0,1,0]),y>=0)
        np.testing.assert_array_equal(e,[.5,.5,1.,0.])


if __name__ == "__main__":
    unittest.main()
