"""Rehearse the J1 training path with synthetic differentiable scores and real train prompts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from lt.data import load_rows
from lt.learn import stream, model_hash
from lt.locks import ROOT
from lt.menu_update import extend, prepare, update
from lt.objectives import SINGLES
from lt.worker import task_ce


class Host:
    @staticmethod
    def images(*args,**kwargs):
        return None

    @staticmethod
    def pack(slots,q,m):
        x=torch.tensor([1.,q["prompt"].count(".")*.3,q["prompt"].count("A")*.2])
        return m.up(x),torch.arange(3),list(range(len(q["letters"])))

    @staticmethod
    def logits(packed):
        return torch.stack([p[0] for p in packed])


class J1Update(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_rows(ROOT/"manifests/tune.jsonl")
        cls.c=dict(action="train",fields=SINGLES,panels=["tune"],slots=[0],ref_k=[16],feature="map",
                   objects_per_step=8,routes=["wide"],k=64,menu_beta=.3,lr=.001)

    def test_stream(self):
        orders=[]
        for mode in ("same","rotate","semantic","letter"):
            order=stream(self.rows,dict(self.c,menu=mode))
            orders.append([s["qids"] for s in order])
            self.assertEqual(2304,len({q for s in order for q in s["qids"]}))
        self.assertNotEqual(orders[0],orders[1])
        self.assertEqual(orders[1],orders[2])
        self.assertEqual(orders[1],orders[3])
        with self.assertRaises(AssertionError):
            stream(self.rows,dict(self.c,menu="letter",panels=["dev1"]))

    def test_update(self):
        m=torch.nn.Module()
        m.up=torch.nn.Linear(3,16)
        host=Host()
        # Give permutations a distinct response even on fake prompts with exactly the same length.
        def pack(slots,q,model):
            x=torch.tensor([1.,len(q["letters"])*.1,.2*q.get("order_shift",0)])
            return model.up(x),torch.arange(3),list(range(len(q["letters"])))
        host.pack=pack
        for mode in ("same","rotate","semantic","letter"):
            c=dict(self.c,menu=mode)
            order=stream(self.rows,c)
            m.zero_grad(set_to_none=True)
            before=model_hash(m)
            with TemporaryDirectory(dir=ROOT/"tmp") as d,patch("lt.learn.inputs",return_value=[]):
                w,sha=prepare(host,m,self.rows,order,c,Path(d),"locked")
            self.assertEqual(64,len(sha))
            self.assertEqual(before,model_hash(m))
            self.assertEqual(w>0,mode in ("semantic","letter"))
            a=[(host.pack([],self.rows[0]["questions"][f],m),self.rows[0]["questions"][f])
                for f in SINGLES]
            extend(host,[],m,a,order[0])
            scores=host.logits([p for p,q in a])
            ce=task_ce(scores,a)
            loss,out=update(scores,a,ce,mode,w)
            loss.backward()
            self.assertTrue(torch.isfinite(m.up.weight.grad).all() and m.up.weight.grad.norm()>0)
            self.assertAlmostEqual(float(ce.mean().detach())+w*out["penalty"],out["objective"],places=5)

