"""OV direction-preserving controls. Synthetic numerical examples only."""
import unittest
import numpy as np
import torch
from leanlayout.factor import variants,generate
from leanlayout.rules import control
from leanlayout.score import direction
from semanticbudget.groups import CELLS,spans
from semanticbudget.layout import MASKS


class LeanLayout(unittest.TestCase):
    def test_count_matching(self):
        for a,b in [(1,7),(20,31),(17,61),(123,45)]:
            (i,j),exact = control("panel-4",a,b)
            self.assertTrue(exact and not {a,b}&{i,j})
            stay = lambda u,v:np.bincount(MASKS[u][MASKS[u]==MASKS[v]],minlength=3)
            np.testing.assert_array_equal(stay(a,b),stay(i,j))

    def test_missing_contrast(self):
        x = torch.arange(576).view(-1,1).float()
        ids = torch.as_tensor(CELLS.reshape(36,16))
        constant = torch.empty_like(x)
        constant[ids] = x[ids].mean(1,keepdim=True)
        for k in (8,35,90):
            z = MASKS[k]
            m = variants(x,z)
            h,i = m["joint"]
            f,j = m["density"]
            w,t = m["detail"]
            self.assertTrue(torch.equal(f,constant[i]) and torch.equal(i,j))
            self.assertTrue(torch.equal(t,torch.arange(576)))
            self.assertTrue(torch.equal(w[ids].mean(1),x[ids].mean(1)))
            self.assertTrue(torch.equal(w[i],h) and not torch.equal(h,f))
            v, = generate(x,{k:z},False)
            self.assertTrue(v[0]==k and torch.equal(v[1],h) and torch.equal(v[2],i))
            self.assertTrue(torch.equal(variants(constant,z)["detail"][0],constant))

    def test_signed_delta(self):
        vals = np.array([[[2,2],[1,1]],[[1,-2],[1,1]]])
        ps = np.array([[[0,0],[1,1]],[[0,1],[0,0]]])
        d,a,b = direction(ps,vals)
        self.assertEqual(d.tolist(),[[1,1],[0,-3]])
        self.assertEqual((a.sum(),b.sum()),(2,1))
