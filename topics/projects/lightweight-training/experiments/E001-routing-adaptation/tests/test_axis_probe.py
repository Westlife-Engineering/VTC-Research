"""CPU fixtures for the DScale7 worker. No registered runs or panel files."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import axis_probe as p, axis_choice as ac, fit_probe as fp, rate_probe as rp, scale_probe as sp
from lt.records import new

try:
    from test_scale_probe import Host, rows
except ModuleNotFoundError:
    from tests.test_scale_probe import Host, rows


class AxisProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root/"scores/dscale7-prereg/AXIS-EVAL.md"
        self.plan.parent.mkdir(parents=True)
        self.plan.write_text("synthetic")
        for obj,key,value in ((p,"ROOT",self.root),(rp,"ROOT",self.root),(p.af,"precheck",lambda c:None),
                              (p,"PLAN_SHA",p.digest(self.plan))):
            stub = patch.object(obj,key,value)
            stub.start()
            self.addCleanup(stub.stop)

    def config(self,arm,complete=True):
        d = self.root/"runs"/arm
        d.mkdir(parents=True)
        init = d/"step-00480.pt"
        init.write_bytes(b"synthetic")
        c = dict(p.plan("select","m512",arm,480),manifests=rp.expected("select"),
                 start=0,stop=None,stride=1,side=448,taps=[16],ref_k=[16],slots=[0],
                 model_revision=p.REVISION,dataset_revision=p.REAL,precision="BF16 host / FP32 adapter",
                 attention="sdpa",timeout_seconds=1740,init=str(init),init_sha256=p.digest(init),
                 parents=[d.name],env_hash="env",commit="commit",source_dir="src",source_hash="code",
                 soft_limit=1580)
        new(d/"config.json",dict(c,action="train",label=c["fit_owner"],panels=[p.af.PANEL],
                                 axis_fork_sha256="ancestor"))
        new(d/"result.json",dict(initial_step=384,step=672 if complete else 482,complete=complete,axis_arm=arm))
        new(d/"exit.json",dict(status="passed" if complete else "incomplete"))
        new(d/"fork_delta.json",dict(checkpoint="ancestor",saved=[
            dict(step=480,file=init.name,sha256=c["init_sha256"],candidate=True)]))
        new(d/"evidence.json",{f.name:dict(sha256=p.digest(f)) for f in d.iterdir()})
        return c

    def test_arms_and_snapshot(self):
        self.assertEqual(inspect.getsource(p.evaluate),inspect.getsource(fp.evaluate))
        self.assertEqual(inspect.getsource(p.check_lock),inspect.getsource(sp.check_lock))
        for arm in p.ARMS:
            c = self.config(arm,complete=arm!="coarse_last")
            self.assertEqual(p.precheck(c)["step"],480)
            self.assertEqual(c["fit_owner"],f"DScale7-{arm}-m512")
            other = "reword" if arm != "reword" else "factored"
            for change in (dict(fit_choice="bad"),dict(k=16),dict(init_sha256="changed"),dict(seed=5),
                           dict(slots=[1]),dict(axis_fork="train"),dict(view_probe="view-probe-v1"),
                           dict(fields=["left_right","type","upper_lower"]),dict(routes=["pool","div","global"]),
                           dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(soft_limit=1600),
                           p.plan("select","m512",other,480)):
                with self.subTest(arm=arm,change=change), self.assertRaises(ValueError):
                    p.precheck(dict(c,**change))
            Path(c["init"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"parent step"):
                p.precheck(c)
        for k in (("select","m512","reword",384), ("recheck","m128","factored",576),
                  ("select","m512","replay",480), ("select","t320","coarse_last",672.0)):
            with self.assertRaises(ValueError):
                p.plan(*k)

    def test_parent_fork_binding(self):
        c = self.config("factored")
        d = Path(c["init"]).parent
        for filename,updates in (("config.json",dict(axis_fork_sha256="other")),
                                 ("result.json",dict(initial_step=480)),
                                 ("result.json",dict(axis_arm="reword")),
                                 ("config.json",dict(slots=[1]))):
            file = d/filename
            original = p.read(file)
            file.unlink()
            new(file,dict(original,**updates))
            index = d/"evidence.json"
            index.unlink()
            new(index,{f.name:dict(sha256=p.digest(f)) for f in d.iterdir()})
            with self.assertRaisesRegex(ValueError,"unmatched axis branch"):
                p.precheck(c)
            file.unlink()
            new(file,original)

    def test_panels(self):
        c = self.config("coarse_first")
        batch = rows(768)
        self.assertEqual(p.check_lock(c,batch),
                         [("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        for change in (dict(group_id="0"),dict(visibility="visible"),dict(support_group_ids=["0"])):
            with self.assertRaises(ValueError):
                p.check_lock(c,batch[:-1]+[dict(batch[-1],**change)])
        self.plan.write_text("changed")
        with self.assertRaisesRegex(ValueError,"preregistration"):
            p.precheck(c)

    def test_recheck_original_triplet(self):
        choice = self.root/"scores/select"/ac.RECEIPT
        choice.parent.mkdir()
        new(choice,{})
        c = dict(self.config("factored"),**p.plan("recheck","m512","factored",480),
                 manifests=rp.expected("recheck"),fit_choice=str(choice),fit_choice_sha256=p.digest(choice))
        todo = {}
        host = Host()
        slots = [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[]) for n in (16,64)]
        with patch.object(ac,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(p,"inputs",return_value=slots), patch.object(p,"frozen_init",return_value=host.model), \
             patch.object(p,"note"), patch.object(p.torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(p,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                p.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            with self.assertRaisesRegex(ValueError,"choice digest"):
                p.precheck(dict(c,fit_choice_sha256="wrong"))
            batch = [dict(r,support_view_ids=["first","second"]) for r in rows(12)]
            result = p.evaluate(host,batch,c,self.root,p.time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],36)
            self.assertEqual(result["fit_probe"],p.VERSION)
            data = [json.loads(line) for line in (self.root/"pred.jsonl").read_text().splitlines()]
            for j,v in enumerate(data):
                self.assertEqual(v["route"],fp.ROUTES[j//3%3])
                self.assertEqual(v["support_view_ids"],["first"])
                self.assertEqual(v["field"],fp.SINGLES[j%3])
                self.assertEqual(v["question_id"],v["field"]+str(j//3))
                self.assertEqual((v["first_id"],v["kq"],v["kr"]),(0,64,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)
