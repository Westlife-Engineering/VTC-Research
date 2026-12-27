import unittest
import torch
import numpy as np
from llavadepth.shared import split_delta,choice
from llavadepth.core import Prefix,mask,names,widths
from llavadepth.score import ARMS,per_pair,aggregate


class PH(unittest.TestCase):
    def test_quarters(self):
        for i in range(4):
            only = widths(f"band{i}")
            drop = widths(f"drop{i}")
            self.assertEqual(sum(only),8*576)
            self.assertEqual(tuple(a+b for a,b in zip(only,drop)),widths("full"))
        self.assertEqual(tuple(a+b for a,b in zip(widths("center"),widths("edges"))),widths("full"))
        self.assertEqual(sum(widths("center")),16*576)
        self.assertEqual(sum(widths("none")),0)
        self.assertEqual(names("rest"),names("pilot")+("front","back"))
        self.assertEqual(widths("front"),(576,)*16+(0,)*16)
        self.assertEqual(widths("back"),widths("front")[::-1])

    def test_mask(self):
        for w in (0,576):
            for padded in (True,False):
                x = mask(2,3,w,padded,torch.ones((),dtype=torch.half))
                length = 2+(576 if padded else w)
                for q in range(3):
                    ok = x[0,0,q].eq(0).nonzero()[:,0].tolist()
                    self.assertEqual(ok,list(range(2+w))+list(range(length,length+q+1)))

    def test_join(self):
        pre = torch.ones(1,32,3,128)
        suffix = torch.zeros(2,32,5,128)
        prefix = Prefix(3,(pre,-pre),3)
        a,b = prefix.update(suffix,suffix,3,{})
        self.assertTrue(torch.equal(a,-b))
        self.assertTrue(a[:,:,:3].eq(1).all() and a[:,:,3:].eq(0).all())
        self.assertRaises(AssertionError,prefix.update,suffix,suffix,3,{})

    def test_metrics(self):
        d = dict(views=[dict(targets=list(t),options=list("ABCD")) for t in ("AB","BA")])
        cases = []
        for i in range(2):
            row = {}
            for a in ARMS:
                pred = [0,1] if a=="none" else [i,1-i]
                if a=="edges":
                    pred = pred[::-1]
                row[a] = dict(top=pred,scores=[[int(x==j) for j in range(4)] for x in pred],mass=[1,1])
            cases.append(dict(arms=row))
        m = {r["arm"]:r for r in aggregate([per_pair(d,cases,list(range(5)))])}
        self.assertEqual(m["full"]["different"],2)
        self.assertEqual(m["full"]["four"],1)
        self.assertEqual(m["edges"]["lost"],4)
        self.assertEqual(m["edges"]["projection"],-1)
        self.assertEqual(m["edges"]["sepboth"],0)
        self.assertEqual(m["none"]["mae"],1)
        self.assertEqual(m["none"]["opposite"],0)


    def test_shared(self):
        a = np.arange(16,dtype=float).reshape(2,2,4)
        b = np.zeros_like(a)
        c,s = split_delta(a,b)
        self.assertTrue(np.allclose(s,0))
        a[1] *= -1
        c,s = split_delta(a,b)
        self.assertTrue(np.allclose(c,0))
        self.assertTrue(np.all(choice(b,[10,6,7,9])==6))
