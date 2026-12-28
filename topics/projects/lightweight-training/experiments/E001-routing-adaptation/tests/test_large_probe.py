"""DScale5 worker tests use synthetic snapshots and the small CPU host."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as fp, large_choice as lc, large_probe as p, rate_probe as rp, scale_probe as sp
from lt.records import new

try:
    from test_scale_probe import Host, rows
except ModuleNotFoundError:
    from tests.test_scale_probe import Host, rows


class LargeProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        lock = root/"scores/dscale5-prereg/LARGE-EVAL.md"
        lock.parent.mkdir(parents=True)
        lock.write_text("synthetic")
        def receipt(d,c,complete):
            self.assertEqual(complete, d.name != "camera")
            return {},p.read(d/"evidence.json"),[]
        for obj,key,value in ((p,"ROOT",root),(rp,"ROOT",root),(p.lf,"precheck",lambda c:None),
                              (p.lf.fit,"receipt",receipt),(p,"PLAN_SHA",p.digest(lock))):
            stub = patch.object(obj,key,value)
            stub.start()
            self.addCleanup(stub.stop)

    def config(self,arm):
        parent = self.root/"runs"/arm
        parent.mkdir(parents=True)
        init = parent/"step-00768.pt"
        init.write_bytes(b"snapshot")
        c = dict(p.plan("select","m512",arm,768), manifests=rp.expected("select"),
              start=0,stop=None,stride=1,side=448,taps=[16],ref_k=[16],slots=[0],model_revision=p.REVISION,
              dataset_revision=p.REAL,precision="BF16 host / FP32 adapter",attention="sdpa",
              timeout_seconds=1740,init=str(init),init_sha256=p.digest(init),parents=[parent.name],
              env_hash=p.lf.fit.ENV,commit="commit",source_dir="src",source_hash="code",soft_limit=1580)
        new(parent/"config.json",dict(c,action="train",label=c["fit_owner"],
                                     panels=[f"large_{arm}_3840"],large_fork_sha256="ancestor"))
        complete = arm != "camera"
        new(parent/"result.json",dict(initial_step=672,step=1152 if complete else 777,complete=complete))
        new(parent/"fork_delta.json",dict(checkpoint="ancestor",saved=[
            dict(step=768,file=init.name,sha256=c["init_sha256"],candidate=True)]))
        new(parent/"evidence.json",{f.name:dict(sha256=p.digest(f)) for f in parent.iterdir()})
        return c

    def test_segment_gates(self):
        self.assertEqual(inspect.getsource(p.evaluate),inspect.getsource(fp.evaluate))
        self.assertEqual(inspect.getsource(p.check_lock),inspect.getsource(sp.check_lock))
        for arm in p.ARMS:
            c = self.config(arm)
            self.assertEqual(p.precheck(c)["step"],768)
            self.assertEqual(c["routes"],["global","div","pool"])
            self.assertEqual(c["slots"],[0])
            for change in (dict(fit_choice="bad"),dict(fit_step=864),dict(k=16),dict(start=1),
                           dict(soft_limit=1600),dict(slots=[1]),dict(routes=["pool","global","div"]),
                           dict(scale_probe=sp.VERSION),dict(init_sha256="bad"),dict(require_cache=False),
                           dict(manifests=rp.expected("recheck")),dict(parents=[]),
                           dict(manifests=dict(reversed(list(c["manifests"].items())))),
                           p.plan("select","m512","camera" if arm=="replay" else "replay",768)):
                with self.subTest(arm=arm,change=change), self.assertRaises(ValueError):
                    p.precheck(dict(c,**change))
            Path(c["init"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"snapshot"):
                p.precheck(c)
        for k in (("select","m512","newnormal",672), ("recheck","m128","camera",1152),
                  ("select","m512","new",768), ("select","t320","camera",1056.0)):
            with self.assertRaises(ValueError):
                p.plan(*k)

    def test_panels(self):
        c = self.config("newnormal")
        batch = rows(768)
        tags = p.check_lock(c,batch)
        self.assertEqual(tags,[("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        for change in (dict(group_id="0"),dict(visibility="visible"),dict(support_group_ids=["0"])):
            with self.assertRaises(ValueError):
                p.check_lock(c,batch[:-1]+[dict(batch[-1],**change)])

    def test_recheck(self):
        choice = self.root/lc.RECEIPT
        new(choice,{})
        c = dict(self.config("camera"),**p.plan("recheck","m512","camera",768),
                 manifests=rp.expected("recheck"),fit_choice=str(choice),fit_choice_sha256=p.digest(choice))
        todo = {}
        host = Host()
        slots = [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[]) for n in (16,64)]
        with patch.object(lc,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(p,"inputs",return_value=slots), patch.object(p,"frozen_init",return_value=host.model), \
             patch.object(p,"note"), patch.object(p.torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(p,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                p.precheck(c)
            todo[c["label"]] = c["init_sha256"]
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
                self.assertEqual((v["first_id"],v["kq"],v["kr"]),(0,64,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)
