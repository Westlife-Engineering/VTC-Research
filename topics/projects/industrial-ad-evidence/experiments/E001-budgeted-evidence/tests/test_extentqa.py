"""PG: segmentation, pairing, displays and intervention sign checks."""
import unittest
import numpy as np
import torch
from engine import tensor_hash
from viewchoice.read import variants
from extentqa.inventory import geometry
from extentqa.panel import match
from extentqa.read import turns, ORDERS, remap
from extentqa.score import assess, effect, coordinate_check
from viewchoice.score import unpack


class ExtentQA(unittest.TestCase):
    def test_hollow(self):
        x = np.zeros((10,10),np.uint8)
        x[2:8,2:8] = 5
        x[3:7,3:7] = 0
        x[0,0] = 5
        z = geometry(x)
        self.assertEqual(z["pixels"],21)
        self.assertEqual(z["share"],20/21)
        self.assertEqual(z["bounds"],[0,0,8,8])

    def test_distinct(self):
        rows = [dict(id=str(i),category="carpet",defect="hole",width=20,height=20,x=x,y=.5,
                     sha256=str(i),pixels=n,frac=n/400) for i,(x,n) in enumerate([(.6,60),(.2,20),(.3,15),(.35,10)])]
        d, = match(rows)
        self.assertTrue(d["high"])
        self.assertEqual(d["ratio"],3)
        self.assertEqual(d["axis"],"x")

    def test_same_coordinates(self):
        raw = torch.arange(196,dtype=torch.half)[:,None]
        choices = variants(raw)
        v,g = choices["copy"]
        m,h = choices["mean"]
        t = dict(pos=torch.arange(196).expand(3,1,196),ix=torch.arange(196)[None])
        b = dict(keep=g,pos=t["pos"][:,:,g],bare=v)
        sc = [dict(choices=choices,use=(v,g))]
        changed = remap(t,b,sc,tensor_hash(v))
        self.assertTrue(torch.equal(changed["bare"],v))
        self.assertEqual(sorted(changed["pos"][0,0].tolist()),sorted(h.tolist()*2))
        self.assertTrue(torch.equal(b["pos"][0,0],g))

    def test_prompt(self):
        for i,j in ORDERS:
            ims = ["L","S"][::-1 if i else 1]
            t = turns(ims,"larger",j)[0]["content"]
            self.assertEqual([v["image"] for v in t if v["type"]=="image"],ims)
            label = "AB"[i^j]
            self.assertIn(label+". "+("First","Second")[i]+" image",t[-1]["text"])
            out = dict(raw=label+".",scores=[3,2,0,0,0],tokens=[32+(i^j)],stop="eos")
            self.assertEqual(unpack(out,i,j,[32,33])[1:],(1,0))

    def test_same_answers_distinct_shift(self):
        sign = np.array([1,-1,1,-1])[:,None,None]
        x = np.ones((4,4,3))*sign
        y = x.copy()
        y[...,0] *= .5
        row = dict(full=x,mean=x,copy0=x,copy1=-x,same0=y,same1=-y)
        a,b = coordinate_check([({},row)],{})
        for z in (a,b):
            self.assertEqual(z["changed"],0)
            self.assertEqual(z["same_minus_copy"],-.5)

    def test_signal(self):
        sign = np.array([1,-1])[None,:,None]
        x = np.ones((2,2,4,3))*sign[...,None]
        _,_,m = assess(x,sign)
        self.assertEqual(m["all8"],2)
        self.assertEqual(m["signal_all"],2)
        z = effect(x,-x)
        self.assertEqual((z["contrast"],z["first_to"],z["inverse_away"]),(1,8,8))
        z = effect(abs(x),-abs(x))
        self.assertEqual((z["shared"],z["contrast"]),(1,0))


if __name__=="__main__":
    unittest.main()
