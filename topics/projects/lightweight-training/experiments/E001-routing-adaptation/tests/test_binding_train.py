import copy
import io
import json
import os
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from lt import binding_train as j
from lt.data import load_rows
from lt.learn import stream, frozen_init, model_hash
from lt.locks import ROOT
from lt.routes import Routes


def config(**kwargs):
    c=dict(action="train",panels=["j2_matched_384"],arch="m512",require_cache=True,
           manifests={"j2_matched_384.jsonl":j.LOCK},feature="map",init_sha256=j.A2,fields=j.SINGLES,
           slots=[0],taps=[16],side=448,k=64,start=0,stop=None,stride=1,ref_k=[16],deterministic=True,
           seed=42,routes=["wide"],objects_per_step=8,lr=.001,
           binding_signal=j.VERSION,binding_layout="peak",binding_task="split")
    return c|kwargs


def ex(target):
    ids={"A":"x","B":j.NONE,"C":"y"}
    return dict(letters=list(ids),option_ids=ids,target=target,semantic_answer=ids["ABC"[target]],
                prompt="prompt",options=ids.copy())


def example(target):
    return dict(pair_id="pair",pair_kind="VV",pair_side=int(target/2),
                questions=dict(type=ex(target),loc=ex(2-target)))


class Objectives(unittest.TestCase):
    def test_restriction(self):
        x=torch.tensor([[1.,0.,9.,100.,2.,-1.]],requires_grad=True)
        e=[((0,0,[4,3,0]),ex(2))]
        loss=j.conditional(x,e)
        self.assertTrue(torch.allclose(loss,torch.log1p(torch.exp(torch.ones(1)))))
        loss.sum().backward()
        self.assertEqual(int(x.grad.count_nonzero()),2)
        self.assertLess(float(x.grad[0,0]),0.)
        self.assertEqual(float(x.grad[0,3]),0.)
        with self.assertRaises(ValueError):
            j.conditional(x,[((0,0,[4,3,0]),ex(1))])

    def test_targets(self):
        x,y=example(0),example(2)
        for arm,expected in zip(("repeat","appearance","position","both"),
                                ((0,2),(2,2),(0,0),(2,0)),strict=True):
            qs=j.targets(x,y,arm)
            self.assertEqual(tuple(q["target"] for q in qs),expected)
            for f,r in enumerate(j.targets(y,x,arm)):
                self.assertEqual(2-r["target"],expected[f])
        y["questions"]["loc"]["prompt"]="shift"
        with self.assertRaises(ValueError):
            j.targets(x,y,"both")

    def test_exclusions(self):
        for layout,task in j.ARMS:
            j.validate(config(binding_layout=layout,binding_task=task))
        for change in [dict(slots=[1]),dict(seed=4),dict(binding_layout="off"),dict(fields=["loc"]),
                       dict(menu="both"),dict(manifests={}),dict(init_sha256="ff"),dict(k=32)]:
            with self.assertRaises(ValueError):
                j.validate(config(**change))


@unittest.skipUnless(os.environ.get("LT_TEST_J3")=="1","needs locked J2 manifest and A2 weights")
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_rows(ROOT/"manifests/j2_matched_384.jsonl")

    def test_all_streams(self):
        for layout,task in j.ARMS:
            c=config(binding_layout=layout,binding_task=task)
            order=stream(self.rows,c)
            counts=Counter(i["component"] for i in order)
            self.assertEqual(counts[None],288)
            for i in range(0,len(order),2):
                a,b=order[i:i+2]
                self.assertEqual(a["component"],b["component"])
                if a["component"]:
                    j.targets(*self.rows[i:i+2],a["component"])
            if task=="split":
                self.assertEqual(counts["appearance"],48)
                self.assertEqual(counts["position"],48)
            else:
                self.assertEqual(counts[task],96)
        bad=copy.deepcopy(self.rows)
        bad[2]["pair_side"]=1
        with self.assertRaises(ValueError):
            stream(bad,config())

    def test_cpu_training_step(self):
        path=Path("configs/j3-train-64.json")
        init=json.loads(path.read_text())["jobs"][0]["init"]
        def grid(seed):
            g=torch.Generator().manual_seed(seed)
            return dict(hw=(16,16),z=torch.randn(256,3584,generator=g).bfloat16(),
                        h16=torch.randn(256,4,1280,generator=g).bfloat16())
        def pack(slots,q,model):
            slot=slots[-1]
            result=model(slot["z"],slot["extra"])
            slot["adapted"]=result.detach()
            return result,slot["idx"].expand(3,-1),list(range(len(q["letters"]))),None
        host=SimpleNamespace(device="cpu",images=lambda row,*a,**kw:
             Routes(grid(100+row["pair_side"]),[grid(1)]),pack=pack,
             logits=lambda packed:torch.stack([p[0][:,:9].float().mean(0) for p in packed]))
        weights=set()
        for layout,task in j.ARMS:
            c=config(binding_layout=layout,binding_task=task,init=init)
            torch.manual_seed(42)
            m=frozen_init(c,host)
            weights.add(model_hash(m))
            buf=io.StringIO()
            ce,aux=j.batch(host,m,self.rows,stream(self.rows,c)[:8],c,0,buf)
            self.assertEqual(len(ce),8)
            self.assertGreater(aux,0)
            self.assertGreater(m.up.weight.grad.norm().item(),0.)
            self.assertTrue(all(p.grad is None for p in m.base.parameters()))
            self.assertEqual(m.content_up.weight.grad is None,layout in ("native","off"))
            log=list(map(json.loads,buf.getvalue().splitlines()))
            self.assertEqual(len(log),8)
            self.assertEqual(sum(bool(a["extra"]) for a in log),2)
        self.assertEqual(len(weights),1)
