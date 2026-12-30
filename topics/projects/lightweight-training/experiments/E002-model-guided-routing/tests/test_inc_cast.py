import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from e002 import inc_cast as w, inc_cast_check as check, inc_cast_stats as stats


class Directions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(42)
        cls.cells = list(range(192))
        cls.ids = w.op._layout(cls.cells)[1]
        cls.x,cls.y,cls.p,cls.q = [torch.randn(192,3584,generator=gen).bfloat16() for _ in range(4)]
        cls.src = dict(V=w.donor(cls.x,cls.y,cls.ids),N=w.donor(cls.p,cls.q,cls.ids))
        cls.out,cls.record = w.apply(cls.x,cls.y,cls.src,cls.ids)
        cls.c1,cls.trace = w.op.build(cls.x,cls.y,cls.cells)

    def test_match(self):
        self.assertTrue(torch.equal(self.c1["b"],self.out["V"]))
        check.check_dose(self.record,len(self.x),self.record["means"],("V",self.trace))

    def test_leave_window_out(self):
        q = self.y.clone()
        q[self.ids==2] *= 17
        a = w.donor(self.x,q,self.ids)
        self.assertTrue(torch.equal(self.src["V"][2],a[2]))
        self.assertFalse(torch.equal(self.src["V"][3],a[3]))

    def test_switch_blind(self):
        rev = dict(V=self.src["N"],N=self.src["V"])
        out,_ = w.apply(self.x,self.y,rev,self.ids)
        self.assertTrue(torch.equal(out["V"],self.out["N"]))
        rev["N"] = rev["N"].roll(1792,1)
        out,_ = w.apply(self.x,self.y,rev,self.ids)
        self.assertTrue(torch.equal(out["N"],self.out["v"]))

    def test_direct(self):
        x = self.x.double()
        y = self.y.double()
        mu = (self.q.double()-self.p.double())[self.ids!=0].mean(0)
        e = x[0]/x[0].norm()
        tangent = mu-(mu@e)*e
        center = (y[0]@e)*e
        expected = center+tangent/tangent.norm()*(y[0]-center).norm()
        torch.testing.assert_close(self.out["N"][0].double(),expected,rtol=.005,atol=2e-5)

    def test_gram(self):
        gram = w.gram(self.y).double()
        z = torch.nn.functional.normalize(self.out["V"].double())
        self.assertAlmostEqual(self.record["dose"]["V"]["gram_rms"],float((z@z.T-gram).square().mean().sqrt()),6)

    def test_zero(self):
        with self.assertRaises(ValueError):
            w.apply(self.x,self.x,self.src,self.ids)
        with self.assertRaises(ValueError):
            w.apply(self.x,self.y,dict(self.src,N=self.src["V"]*0),self.ids)

    def test_witness(self):
        rec = copy.deepcopy(self.record)
        rec["dose"]["V"]["sha"] = "1"*64
        rec["checksum"] = w.op._checksum({k:v for k,v in rec.items() if k!="checksum"})
        with self.assertRaises(ValueError):
            check.check_dose(rec,len(self.x),rec["means"],("V",self.trace))
        with self.assertRaises(ValueError):
            check.check_dose(self.record,len(self.x),dict(V="0"*64,N=self.record["means"]["N"]))

    def test_query_files(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        inputs = {k:dict(image=k+".png") for k in "VNO"}
        sample = SimpleNamespace(data=Path("data"),items=inputs,support_image=lambda rid:Path(rid))
        with patch.object(w.data,"receivers",return_value={k:k for k in inputs}), \
             patch.object(w,"load",side_effect=lambda path,device:path) as reader, \
             patch.object(w.normal,"endpoints",side_effect=RuntimeError("stop at tower")):
            with self.assertRaisesRegex(RuntimeError,"stop at tower"):
                w.one("ad",sample,SimpleNamespace(device="cpu"),dict(pair_id="i",support={"R1":"ref"}),
                      {},"R1",{},None,None,Mock(),None,True)
            self.assertEqual([a.args[0] for a in reader.call_args_list],
                             [Path("ref")]+[Path("data")/a["image"] for a in inputs.values()])

    def test_store(self):
        with TemporaryDirectory() as d:
            s = w.Store(Path(d)/"examples")
            for r in "NO":
                w.Pathway(s,"pair",r,None,None,None,None,None).put(("t","V","question"),{})
            self.assertEqual(len(s.keys),2)

    def test_counterfactual(self):
        z = stats.change(np.array([[1.,1,0],[0,0,1],[-1,0,0]]),np.zeros((3,3)))
        np.testing.assert_array_equal(z["W"],[1,.5,0])
        np.testing.assert_array_equal(z["yes"],[1,0,0])


def simulated():
    for product in range(4):
        for j in range(2):
            i = f"{product}/{j}"
            peer = f"{product}/{1-j}"
            for m in w.MODELS:
                for s in w.SUPPORTS:
                    for r in "VNO":
                        for g in "tp":
                            for a in "VNvn":
                                hit = int(g=="t" and a=="V" and m=="ad")
                                yield dict(pair_id=i,peer=peer,receiver=r,arm=a,model=m,support=s,region=g,
                                     product=str(product),camera="c",batch="b",bin="tiny",code="QS",n_u=448,
                                     view_id=(i+r if r!="O" else peer+"N"),m=hit,yes=hit,invalid=0)


class Statistics(unittest.TestCase):
    def test_gates(self):
        z = stats.summarize(*stats.index(simulated()),draws=32)
        for rec in z["decision"]:
            self.assertEqual(rec["passed"],rec["model"]=="ad")
        for rec in z["main"]:
            if rec["contrast"]=="O" and rec["term"]=="E" and rec["metric"]=="W" and rec["kind"]=="real-blind":
                self.assertEqual(rec["value"],0 if rec["model"]=="qwen" else .5)
        self.assertEqual(len(z["examples"]),96)

    def test_crossing(self):
        records = list(simulated())
        with self.assertRaises(ValueError):
            stats.index(records[1:])
        with self.assertRaises(ValueError):
            stats.index(records+records[-1:])
        with self.assertRaises(ValueError):
            stats.index([dict(z,view_id=z["pair_id"]+"N") if z["receiver"]=="O" else z for z in records])
