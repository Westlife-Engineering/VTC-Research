"""Synthetic DScale9 worker gates and B3 CPU replay. No registered execution files."""
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as fp, rate_probe as rp, balance_probe as p, balance_choice as sc
from lt.records import new


def rows(n):
    return [dict(group_id=str(i),object_id=str(i),view_id=str(i),role="train",support_role="train",
                 support_group_ids=["s"],support_view_ids=["v"],
                 visibility=("normal","visible","visible","invisible")[i%4],
                 questions={f:dict(letters=["A","B"],option_ids={"A":0,"B":1},target=i%2,
                                   prompt="test",question_id=f+str(i)) for f in fp.SINGLES})
            for i in range(n)]


class Host:
    writes = hits = 0
    model = torch.nn.Identity()
    text = SimpleNamespace(tok=SimpleNamespace(decode=lambda ids:"A"))

    def images(self,row,slots,must_hit):
        assert slots == [0] and must_hit
        self.hits += 2

    def pack(self,slots,q,m):
        return list(range(82)), torch.zeros(3,82), [0,1], [(0,16),(17,81)]

    def logits(self,batch):
        return torch.tensor([[1.,0.,-1.]]*len(batch))


class BalanceProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.root = Path(tmp.name)
        for obj,key,value in ((p,"ROOT",d),(rp,"ROOT",d),(p.bf,"precheck",lambda c:None)):
            stub = patch.object(obj,key,value)
            stub.start()
            self.addCleanup(stub.stop)
        lock = patch.object(p.bf,"locks",return_value=({},p.BALANCE_SHA))
        self.roster = lock.start()
        self.addCleanup(lock.stop)
        parent = d/"runs/synthetic"
        parent.mkdir(parents=True)
        init = parent/"step-00480.pt"
        init.write_bytes(b"snapshot")
        c = self.c = dict(p.plan("select","m512","matched",480), manifests=rp.expected("select"),
              start=0,stop=None,stride=1,side=448,taps=[16],ref_k=[16],slots=[0],model_revision=p.REVISION,
              dataset_revision=p.REAL,precision="BF16 host / FP32 adapter",attention="sdpa",
              timeout_seconds=1740,init=str(init),init_sha256=p.digest(init),parents=[parent.name],
              env_hash="env",commit="commit",source_dir="src",source_hash="code",soft_limit=1580)
        new(parent/"config.json",dict(c,action="train",label=c["fit_owner"],
                                     panels=["balance_matched_2304"],balance_fork_sha256="ancestor"))
        new(parent/"result.json",dict(initial_step=384,step=672,complete=True,historical_inputs_verified=2304))
        new(parent/"exit.json",dict(status="passed"))
        new(parent/"fork_delta.json",dict(checkpoint="ancestor",saved=[
            dict(step=480,file=init.name,sha256=c["init_sha256"],candidate=True)]))
        new(parent/"evidence.json",{f.name:dict(sha256=p.digest(f)) for f in parent.iterdir()})

    def test_endpoint_and_protocol(self):
        self.assertEqual(inspect.getsource(p.evaluate),inspect.getsource(fp.evaluate))
        self.assertEqual(inspect.getsource(p.check_lock),inspect.getsource(rp.check_lock))
        self.assertEqual(p.precheck(self.c)["step"],480)
        for k in (("select","m512","random",384), ("recheck","m128","matched",576),
                  ("select","m512","repeat",480), ("select","t320","random",672.0)):
            with self.assertRaises(ValueError):
                p.plan(*k)
        for change in (dict(fit_choice="bad"),dict(fit_step=576),dict(k=16),dict(start=1),
                       dict(soft_limit=1600),dict(slots=[1]),dict(rate_probe="bad"),dict(init_sha256="bad"),
                       dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(require_cache=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                p.precheck(dict(self.c,**change))
        Path(self.c["init"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            p.precheck(self.c)

    def test_anchor(self):
        batch = rows(768)
        tags = p.check_lock(self.c,batch)
        self.assertEqual(tags,[("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        for change in (dict(group_id="0"),dict(visibility="visible"),dict(support_group_ids=["0"])):
            with self.assertRaises(ValueError):
                p.check_lock(self.c,batch[:-1]+[dict(batch[-1],**change)])

    def test_recheck_and_replay(self):
        choice = self.root/sc.RECEIPT
        new(choice,{})
        c = dict(self.c,**p.plan("recheck","m512","matched",480),manifests=rp.expected("recheck"),
                 fit_choice=str(choice),fit_choice_sha256=p.digest(choice))
        todo = {}
        host = Host()
        slots = [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[]) for n in (16,64)]
        with patch.object(sc,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(p,"inputs",return_value=slots), patch.object(p,"frozen_init",return_value=host.model), \
             patch.object(p,"note"), patch.object(p.torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(p,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                p.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            result = p.evaluate(host,rows(12),c,self.root,p.time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],36)
            data = [json.loads(line) for line in (self.root/"pred.jsonl").read_text().splitlines()]
            for j,v in enumerate(data):
                self.assertEqual(v["route"],fp.ROUTES[j//3%3])
                self.assertEqual(v["field"],fp.SINGLES[j%3])
                self.assertEqual((v["first_id"],v["kq"],v["kr"]),(0,64,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)

    def test_balance_lock_and_narrow_gate(self):
        self.assertIs(self.c["balance_probe"],True)
        self.assertEqual(self.c["label"],"DScale9-select-matched-m512-480")
        for change in (dict(balance_probe=1),dict(fit_stage="recheck",balance_mode="random"),
                       dict(manifests=dict(reversed(self.c["manifests"].items()))),
                       dict(scale_probe=True),dict(fit_choice_sha256="bad"),dict(balance_mode="replay")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                p.precheck(dict(self.c,**change))
        self.roster.return_value = ({}, "bad")
        with self.assertRaisesRegex(ValueError,"roster"):
            p.precheck(self.c)

    def test_incomplete_segment_requires_actual_coverage(self):
        d = Path(self.c["init"]).parent
        def receipt(step,n):
            (d/"exit.json").write_text(json.dumps(dict(status="incomplete")))
            (d/"result.json").write_text(json.dumps(dict(initial_step=384,step=step,complete=False,
                                                         historical_inputs_verified=n)))
            (d/"evidence.json").write_text(json.dumps({f.name:dict(sha256=p.digest(f)) for f in d.iterdir()
                                                       if f.name != "evidence.json"}))
        receipt(480,768)
        self.assertEqual(p.precheck(self.c)["step"],480)
        for step,n in ((479,760),(480,767),(672,2304)):
            receipt(step,n)
            with self.assertRaisesRegex(ValueError,"branch"):
                p.precheck(self.c)
