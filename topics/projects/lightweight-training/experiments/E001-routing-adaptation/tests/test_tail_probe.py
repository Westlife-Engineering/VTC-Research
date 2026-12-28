"""Synthetic A14 admission, held-out identities and B3 replay. No execution data."""
from contextlib import ExitStack
from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from lt import tail_probe as p
from lt.learn import model_hash
from lt.records import new
if __package__:
    from .test_scale_probe import Host, rows
else:
    from test_scale_probe import Host, rows


training = p.training


class TailProbe(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = d = Path(tmp.name)
        for path in ("records","scores/a14-prereg","provenance","src/configs","configs"):
            (d/path).mkdir(parents=True)
        for base in ("records","scores/a14-prereg"):
            plan = d/base/"TAIL-SEEDS-EVAL.md"
            plan.write_text("synthetic preregistration")
        for key,h in (("model.json","HOST"),("pip.freeze","ENV")):
            path = d/"provenance"/key
            path.write_text(key)
            self.stack.enter_context(patch.object(p.ts.ft,h,p.digest(path)))
        (d/p.ts.SPEC).write_text("synthetic training")
        self.stack.enter_context(patch.multiple(p,ROOT=d,EXP=d,PLAN=p.digest(plan)))
        self.stack.enter_context(patch.object(p.ts,"RUNS",d/"runs"))
        self.a8 = self.stack.enter_context(patch.object(p,"a8_acceptance"))
        self.source = self.stack.enter_context(patch.object(p.ts,"source"))
        self.points = {}
        for i,(a,s) in enumerate(p.CELLS):
            label = f"A14-tail-{a}-{s}"
            point = dict(label=label,run=f"20001212T123456Z-gpu41-{i:032x}",file=f"{i+4:064x}",
                         model=model_hash(Host.model) if not i else f"{i:064x}")
            self.points[label] = {"saved":{"384":point}}
        self.stack.enter_context(patch.object(p,"training",return_value={"reports":self.points}))
        self.training = d/"scores/training"
        self.control = d/"scores/a8"
        for folder in (self.training,self.control):
            folder.mkdir()
            new(folder/"summary.json",{})
        self.batch = [dict(row,category=i,supports=["img"]) for i,row in enumerate(rows(24))]
        path = d/"a6_recheck.jsonl"
        path.write_text("".join(json.dumps(row)+"\n" for row in self.batch))
        self.stack.enter_context(patch.dict(p.fp.LOCK,{p.PANEL:p.digest(path)}))
        self.stack.enter_context(patch.dict(p.HOST,manifests={str(path):p.digest(path)}))
        self.spec = self.grid()
        for base in (d,d/"src"):
            new(base/p.SPEC,self.spec)
        self.c = dict(**p.HOST,**self.spec["common"],**self.spec["jobs"][0],soft_limit=1580,
                      source_dir=str(d/"src"),source_hash="sha",commit="git")

    def grid(self):
        return p.grid(self.training,self.control)[0]

    def test_training_receipt(self):
        register = self.root/"register"
        register.mkdir()
        self.stack.enter_context(patch.object(p,"REGISTER",register))
        recipes = {"jobs":[],"common":{}}
        controls = {}
        for a,s in p.CELLS:
            name = f"A14-tail-{a}-{s}"
            report = self.points[name]
            final = report["saved"]["384"]
            d = p.ts.run_dir(final["run"])
            d.mkdir(parents=True)
            pt = d/"step-00384.pt"
            pt.write_text(name)
            final["file"] = p.digest(pt)
            reg = register/(d.name+".json")
            new(reg,{})
            new(d/"evidence.json",{pt.name:{"sha256":final["file"]}})
            new(d/"result.json",dict(step=384,total_steps=384,model_hash=final["model"]))
            job = dict(label=name,arch=a,seed=s)
            recipes["jobs"].append(job)
            new(d/"config.json",dict(**p.ts.HOST,**job,source_hash="h",source_dir="src",
                                     commit="git",soft_limit=1580))
            owner = p.st.owner(a,"original",s)
            saved = {"288":{"file":"fork"},"384":dict(run="old",file="pt",weights="ctrl")}
            controls[owner] = dict(saved=saved)
            report.update(job,candidate_step=384,prefix=saved["288"],
                          control=dict(label=owner,run="old",file="pt",model="ctrl"),
                          suffix=dict(events=768,objects=768,questions=2304,qids=2304,
                                      query_tokens=147456,ref_tokens=36864),
                          full_exposure=dict(events=3072,objects=3072,questions=9216,qids=9216),
                          runs=[dict(run=d.name,register=p.digest(reg),evidence=p.digest(d/"evidence.json"))])
        path = self.root/p.ts.SPEC
        path.write_text(json.dumps(recipes))
        receipt = dict(config=p.digest(path),a8={k:list(v) for k,v in p.ts.A8.items()},reports=self.points,
                       script=p.digest(p.ts.__file__),model=p.ts.ft.HOST,env=p.ts.ft.ENV,
                       manifest=p.ts.ft.LOCKS[p.ts.PANEL],a9=str(self.control),
                       a9_sha256=p.digest(self.control/"summary.json"),
                       modules={**p.st.modules(),"supervision_ledger":p.digest(p.ts.sl.__file__)})
        def parent(d,action):
            return p.read(d/"config.json"),p.read(d/"evidence.json")
        with patch.object(p,"summary",return_value=receipt),patch.object(p.fr,"receipt",side_effect=parent), \
             patch.object(p.ts,"load_a9",return_value=controls),patch.object(p.ts,"grid",return_value=recipes):
            self.assertEqual(training(self.training),receipt)
            report["control"]["model"] = "changed"
            with self.assertRaisesRegex(ValueError,"control"):
                training(self.training)
            report["control"]["model"] = "ctrl"
            pt.write_text("replaced")
            with self.assertRaisesRegex(ValueError,"checkpoint"):
                training(self.training)

    def test_grid(self):
        self.assertEqual(self.spec["batch"],"A14.recheck")
        self.assertEqual([(j["arch"],j["seed"]) for j in self.spec["jobs"]],p.CELLS)
        self.assertEqual(len(self.spec["jobs"]),4)
        self.a8.assert_called_once_with(self.control)
        self.assertNotIn("fit_choice",self.c)
        self.assertEqual(self.c["panels"],["a6_recheck"])
        for case in (("select","m512","tail_cosine",384,17),("recheck","m512","constant",384,17),
                     ("recheck","t320","tail_cosine",336,17),("recheck","t320","tail_cosine",384,42),
                     ("recheck","m1536","tail_cosine",384,2026),("recheck","t320","tail_cosine",384.,17)):
            with self.subTest(case=case),self.assertRaises(ValueError):
                p.plan(*case)
        self.points["A14-tail-t320-17"] = self.points["A14-tail-m512-17"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.grid()

    def test_gate(self):
        p.precheck(self.c)
        for change in (dict(seed=42),dict(tail_probe=1),dict(fit_step=336),dict(soft_limit=1581),
                       dict(fit_stage="select"),dict(init_sha256="changed"),dict(tail_weights="changed"),
                       dict(init="other"),dict(k=16),dict(slots=[1]),dict(ref_k=[64]),dict(parents=[]),
                       dict(start=1),dict(fit_choice="bad"),dict(routes=["div"]),dict(arch="t320"),
                       dict(deterministic=1),dict(seed_probe=True),dict(manifests={}),dict(require_cache=False)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                p.precheck(dict(self.c,**change))
        (self.control/"summary.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError,"protocol"):
            p.precheck(self.c)
        (self.root/"records/TAIL-SEEDS-EVAL.md").write_text("different")
        with self.assertRaisesRegex(ValueError,"preregistration"):
            self.grid()

    def test_host(self):
        self.assertEqual(inspect.getsource(p.sp.evaluate),inspect.getsource(p.fp.evaluate))
        host = Host()
        private = p.ts.private

        def stub(module):
            actual = private(module)
            actual.SIZE = 24
            actual.note = lambda **kw: None
            actual.frozen_init = lambda *args: host.model
            actual.inputs = lambda *args: [dict(z=torch.arange(n),idx=torch.arange(n),
                                                meta={},sources=[]) for n in (16,64)]
            return actual

        with patch.object(p.ts,"private",side_effect=stub),patch.object(torch.cuda,"max_memory_allocated",return_value=0):
            tags = p.check_lock(self.c,self.batch)
            self.assertEqual(tags,[(p.PANEL,i) for i in range(24)])
            for change in (dict(group_id="0"),dict(support_group_ids=["0"]),dict(view_id="drift"),
                           dict(visibility="normal"),dict(role="design")):
                batch = deepcopy(self.batch)
                batch[-1].update(change)
                with self.subTest(change=change),self.assertRaises(ValueError):
                    p.check_lock(self.c,batch)
            out = p.evaluate(host,self.batch,self.c,self.root,time.monotonic())
        self.assertTrue(out["complete"])
        self.assertEqual(out["predictions"],72)
        self.assertEqual(out["fit_probe"],p.VERSION)
        self.assertNotEqual(p.sp.VERSION,p.VERSION)
        self.assertEqual(out["checkpoint"],384)
        self.assertEqual(len((self.root/"pred.jsonl").read_text().splitlines()),72)


if __name__=="__main__":
    unittest.main()
