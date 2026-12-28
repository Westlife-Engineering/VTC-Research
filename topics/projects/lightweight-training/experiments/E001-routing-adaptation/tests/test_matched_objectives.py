import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from lt.data import load_rows
from lt.learn import stream,model_hash
from lt.locks import ROOT,digest
from lt.matched_objectives import terms,preferences,prepare,batch,MODES,LOCK
from lt.objectives import SINGLES


class Toy:
    def images(self,row,slots,must_hit):
        return row["image_sha256"]

    def pack(self,slots,q,m):
        return m.up(slots),torch.arange(2),list(range(len(q["letters"])))

    def logits(self,packs):
        return torch.stack([p[0] for p in packs])


class Matching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=ROOT/"manifests/j2_matched_384.jsonl"
        assert digest(path)==LOCK
        cls.rows=load_rows(path)
        cls.cfg=dict(manifests={str(path):LOCK},panels=[path.stem],action="train",slots=[0],
                     ref_k=[16],k=64,fields=SINGLES,routes=["wide"],feature="map",
                     lr=.001,objects_per_step=8,require_cache=True,contrast_beta=.3)

    def test_order(self):
        order=[stream(self.rows,dict(self.cfg,contrast=mode)) for mode in MODES]
        self.assertTrue(all(s==order[0] for s in order))
        with self.assertRaises(AssertionError):
            stream(self.rows,dict(self.cfg,contrast="task",menu="same"))

    def test_differences(self):
        x,y=torch.tensor(-2.),torch.tensor(6.)
        scores=[terms(x,y,m) for m in ("difference","point","weak")]
        self.assertLess(scores[0],scores[1])
        self.assertLess(scores[1],scores[2])
        for m in ("difference","point","weak"):
            self.assertAlmostEqual(float(terms(x,x,m)),float(torch.nn.functional.softplus(-x)),places=6)
            self.assertTrue(torch.equal(terms(x,y,m),terms(y,x,m)))
        self.assertTrue(torch.equal(terms(x,y,"difference"),terms(x+2,y-2,"difference")))
        with self.assertRaises(ValueError):
            terms(x,y,"unknown")

    def test_true_foil_signs(self):
        for a,b in zip(self.rows[:8:2],self.rows[1:8:2]):
            examples=[]
            z=torch.zeros(6,9)
            for r in [a,b]:
                for f in SINGLES:
                    q=r["questions"][f]
                    z[len(examples),q["target"]]=1.
                    examples.append(((None,None,list(range(len(q["letters"])))),q))
            p,m=preferences(z,examples,a["pair_kind"],"point")
            self.assertTrue(all(u==[1.,1.] for u in m.values()))
            self.assertEqual(p>0,a["pair_kind"]!="NI")
            with self.assertRaises(ValueError):
                preferences(z,examples[:3]*2,a["pair_kind"],"point")

    def test_optimizer_inputs(self):
        m=torch.nn.Module()
        m.up=torch.nn.Linear(4,10)
        torch.nn.init.zeros_(m.up.weight)
        def fake(pair,*_):
            return torch.tensor([int(pair[i:i+2],16)/255 for i in range(0,8,2)])
        host=Toy()
        for mode in MODES:
            m.zero_grad(set_to_none=True)
            before=model_hash(m)
            cfg=dict(self.cfg,contrast=mode)
            order=stream(self.rows,cfg)
            with patch("lt.learn.inputs",side_effect=fake),patch("lt.host.slot_info",return_value=[]),TemporaryDirectory(dir=ROOT/"tmp") as tmp:
                weight,sha=prepare(host,m,self.rows,order,cfg,Path(tmp),"log")
                self.assertEqual(model_hash(m),before)
                self.assertEqual(weight>0,mode!="task")
                audit=io.StringIO()
                losses,aux=batch(host,m,self.rows,order[:8],cfg,0,scale=weight,audit=audit)
                records=list(map(json.loads,audit.getvalue().splitlines()))
                self.assertEqual(len(losses),8)
                self.assertEqual(len(records),8)
                self.assertAlmostEqual(sum(v["contribution"] for v in records),aux)
                self.assertEqual(aux>0,mode!="task")
                self.assertGreater(m.up.weight.grad.norm().item(),0.)

