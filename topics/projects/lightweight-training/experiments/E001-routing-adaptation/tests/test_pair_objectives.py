"""P3 CPU checks with real locked training questions, synthetic embeddings and a toy LM."""
from contextlib import ExitStack
from copy import deepcopy
import gzip
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from lt.data import load_rows
from lt.data_build import NONE
from lt.locks import ROOT, digest
from lt.multiview import pair_losses, train_pairs
from lt.pair_fields import FIELDS, pair_fields
from lt.pair_objectives import change_terms, prepare, update, view_ce

CFG = dict(action="train", arch="m512", pair_fields="strict", pair_target="all", pair_mode="change",
           balance="panel", fields=list(FIELDS), routes=["wide"], slots=[0], k=64, lr=.001,
           objects_per_step=8, pair_weights=dict(change=.2), save_steps=[1], soft_limit=300)


class Toy(nn.Module):
    name = "toy"

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(4,5)
        self.up = nn.Linear(5,9)

    def forward(self, x):
        return self.up(self.down(x).tanh())


class Host:
    def __init__(self):
        self.model = nn.Linear(1,1).requires_grad_(False)
        self.calls = []

    def images(self, v, slots, must_hit):
        return torch.tensor(list(bytes.fromhex(v["image_sha256"][:8])), dtype=torch.float32)/255

    def pack(self, x, q, model):
        if model.name.endswith("+map"):
            z = torch.zeros(1, 3584, dtype=torch.bfloat16)
            logits = model(z, x.repeat(2)[None])[0,:9].float()
        else:
            logits = model(x)
        return logits, torch.arange(9).expand(3,9), list(range(len(q["letters"])))

    def logits(self, packed):
        self.calls.append(len(packed))
        return torch.stack([p[0] for p in packed])


def toy_init(c, host):
    if c.get("feature") == "map":
        from lt.evidence import Comparison
        base = nn.Identity()
        base.name = "toy"
        return Comparison(base, "map")
    return Toy()


class TestP3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized()
        cls.source = load_rows(ROOT/"manifests/pair_train.jsonl")
        cls.strict = pair_fields(cls.source)
        masked = pair_fields(cls.source, "masked")
        j = next(i for i,p in enumerate(masked) if any(p[s]["loc"] is None for s in ("left","right")))
        cls.batch = masked[j//8*8:j//8*8+8]
        cls.sample = next(p for p in cls.strict if p["left"]["visibility"] == "visible")

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for target, kwargs in [
            ("lt.learn.frozen_init",dict(side_effect=toy_init)),
            ("lt.learn.inputs",dict(side_effect=lambda x,*args:x)),
            ("lt.learn.slot_info",dict(side_effect=lambda x:[])),
            ("torch.cuda.get_rng_state",dict(return_value=None)),
            ("torch.cuda.set_rng_state",{}),
        ]:
            stack.enter_context(patch(target,**kwargs))

    def test_semantic_hinges(self):
        a, b = deepcopy(self.sample["left"]), deepcopy(self.sample["right"])
        x, y = {}, {}
        for f in FIELDS:
            p, n = a["questions"][f], b["questions"][f]
            n["letters"].reverse()
            true = p["semantic_answer"]
            x[f] = torch.tensor([.6 if p["option_ids"][l] == true else 0. for l in p["letters"]],
                                requires_grad=True)
            y[f] = torch.tensor([.2 if n["option_ids"][l] == true else 0. for l in n["letters"]],
                                requires_grad=True)
        terms = change_terms(a,b,x,y,FIELDS)
        reverse = change_terms(b,a,y,x,FIELDS)
        for f in FIELDS:
            self.assertAlmostEqual(float(terms[f]),.6,places=6)
            torch.testing.assert_close(terms[f],reverse[f])
        torch.testing.assert_close(terms["vis"],pair_losses(a,b,x["vis"],y["vis"])[2])
        sum(terms.values()).backward()
        for f in FIELDS:
            true = a["questions"][f]["semantic_answer"]
            for v,scores,sign in ((a,x,-1.),(b,y,1.)):
                q = v["questions"][f]
                neg = "No" if f=="vis" else NONE
                expected = [sign if q["option_ids"][l] == true else -sign if q["option_ids"][l] == neg
                            else 0. for l in q["letters"]]
                torch.testing.assert_close(scores[f].grad,torch.tensor(expected))
        self.assertTrue(all(v == 0 for v in change_terms(a,b,{f:s*4 for f,s in x.items()},y,FIELDS).values()))
        with self.assertRaises(ValueError):
            change_terms(a,a,x,x,FIELDS)

    def test_independent_batch_gradient(self):
        torch.manual_seed(4)
        model, host = Toy(), Host()
        direct, diffs = [], []
        for p in self.strict[:8]:
            z = {}
            for side in ("left","right"):
                view = p[side]
                z[side] = model(host.images(view,[0],True))
                ce = []
                for f,q in view["questions"].items():
                    v = z[side][:len(q["letters"])]
                    ce.append(F.cross_entropy(v[None],torch.tensor([q["target"]])))
                w = {"visible":2.,"normal":.5,"invisible":1.}[view["visibility"]]
                direct.append(w*sum(ce)/3)
            if p["relation"] == "change":
                pos, neg = ("left","right") if p["left"]["visibility"]=="visible" else ("right","left")
                terms = []
                for f,q in p[pos]["questions"].items():
                    other = p[neg]["questions"][f]
                    d = z[pos] - z[neg]
                    terms.append((1-d[q["target"]]+d[other["target"]]).clamp(min=0))
                diffs.append(sum(terms)/3)
        loss = sum(direct)/16+.2*sum(diffs)/4
        expected = torch.autograd.grad(loss,tuple(model.parameters()))
        buf = io.StringIO()
        stats = update(host,model,self.strict[:8],CFG,0,CFG["pair_weights"],buf)
        self.assertEqual(host.calls,[3]*16)
        self.assertEqual(len(buf.getvalue().splitlines()),16)
        self.assertAlmostEqual(stats["ce"]+.2*stats["change"],float(loss),places=5)
        for p,g in zip(model.parameters(),expected):
            torch.testing.assert_close(p.grad,g,rtol=1e-5,atol=1e-6)

    def test_mask_and_permutation(self):
        populations = []
        for mode in ("change","permuted"):
            host, buf = Host(), io.StringIO()
            stats = update(host,Toy(),self.batch,CFG|dict(pair_mode=mode),0,CFG["pair_weights"],buf)
            self.assertEqual(len(host.calls),16)
            self.assertIn(2,host.calls)
            self.assertLess(stats["change_pairs"].get("loc",0),4)
            views = list(map(json.loads,buf.getvalue().splitlines()))
            self.assertEqual(sum(r["source_group"]!=r["group_id"] for r in views),4 if mode=="permuted" else 0)
            populations.append(sorted((v["view_id"],q["qid"],q["change_eligible"]) for v in views
                                      for q in v["questions"]))
            for v in views:
                if v["visibility"]=="normal":
                    self.assertFalse(any(q["change_eligible"] for q in v["questions"]))
        self.assertEqual(populations[0],populations[1])
        v = next(v for p in self.batch for v in (p["left"],p["right"]) if v["loc"] is None)
        self.assertAlmostEqual(float(view_ce(v,dict(vis=torch.zeros(2),type=torch.zeros(9)))),
                               float(torch.tensor(18.).log()),places=6)
        stats = update(Host(),Toy(),self.batch,CFG|dict(pair_target="vis"),0,CFG["pair_weights"],io.StringIO())
        self.assertEqual(stats["change_pairs"],{"vis":4})

    def test_guard(self):
        for bad in (dict(pair_mode="stable"),dict(balance="binary"),dict(pair_target="loc"),
                    dict(fields=["vis"]),dict(probe_terms=["stable"]),dict(pair_weights={})):
            with self.assertRaises(ValueError):
                prepare(self.source,CFG|bad)

    def test_train_resume_and_legacy(self):
        with TemporaryDirectory() as temp:
            def run(name,legacy=False,**override):
                path = Path(temp)/name
                path.mkdir()
                torch.manual_seed(36)
                c = CFG|override
                if legacy:
                    del c["pair_fields"], c["pair_target"]
                    c.update(fields=["vis"])
                return train_pairs(Host(), self.source[:8] if legacy else self.source, c, path,time.monotonic())
            for bal in ("natural","binary","panel"):
                legacy = run("legacy-"+bal,True,balance=bal)
                self.assertEqual(legacy["step"],1)
            probe = run("probe",pair_mode="probe")
            self.assertTrue(probe["complete"])
            self.assertEqual(probe["step"],0)
            self.assertEqual(probe["probe_valid"],dict(task=3,change=3))
            self.assertEqual(set(probe["pair_weights"]),{"change"})
            mp = run("map",feature="map",pair_mode="probe",pair_target="vis")
            self.assertEqual(mp["probe_valid"],dict(task=3,change=3))
            full = run("full")
            self.assertEqual(full["step"],74)
            for mode in ("task","permuted"):
                result = run(mode,pair_mode=mode,soft_limit=0)
                self.assertEqual(result["exposure"], full["exposure"])
            partial = run("partial",soft_limit=0)
            self.assertEqual(partial["step"],1)
            ckpt = Path(temp)/"partial"/"step-00001.pt"
            resume = dict(resume=str(ckpt),resume_sha256=digest(ckpt))
            resumed = run("resume",**resume)
            self.assertEqual(resumed["model_hash"],full["model_hash"])
            print("P3 equal resume SHA256",full["model_hash"])
            with self.assertRaisesRegex(ValueError,"objective"):
                run("bad",pair_target="vis",**resume)
            with gzip.open(Path(temp)/"full"/"inputs.jsonl.gz") as file:
                logs = list(map(json.loads,file))
            self.assertEqual(len(logs),1184)
            self.assertEqual(len({q["qid"] for r in logs for q in r["questions"]}),3552)
        self.assertFalse(torch.cuda.is_initialized())
