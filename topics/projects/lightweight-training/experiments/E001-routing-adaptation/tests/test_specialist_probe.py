"""A13 gate and B3 replay checks with synthetic weights, panels and features only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import specialist_probe as p, specialist_train as st, specialist_choice as sc
from lt.records import new
from test_scale_probe import Host, rows


class B3(Host):
    def pack(self,slots,q,m):
        return list(range(50)),torch.zeros(3,50),[0,1],[(0,16),(17,33)]

    def logits(self,batch):
        assert len(batch)==3
        return super().logits(batch)


class Probe(unittest.TestCase):
    def test_grid(self):
        labels = set()
        for stage in p.HOLD:
            for k in sc.candidates():
                spec = p.plan(stage,*k)
                labels.add(spec["label"])
                self.assertEqual(spec["routes"],[k[1]])
                self.assertEqual((spec["k"],spec["micro_eval"]),(16,3))
                self.assertEqual(p.ANCHOR in spec["panels"],stage=="select")
                self.assertEqual(spec["fit_step"],k[3])
                if k[3]==0:
                    self.assertEqual(spec["fit_owner"],p.fp.source(k[0],"original",384))
        self.assertEqual(len(labels),56)
        for k in (("wide","start",384),("div","base",24),("wide","slow",96.0),("pool","slow",48),
                  ("div","fast",48),("wide","start",False)):
            self.assertRaises(ValueError,p.plan,"select","m512",*k)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.k = ("m512","wide","slow",48)
        self.h = B3()
        d = self.root/"runs/parent"
        d.mkdir(parents=True)
        path = d/"step-00048.pt"
        path.write_bytes(b"weights")
        label = p.plan("select",*self.k)["fit_owner"]
        new(d/"config.json",dict(label=label,action="train",arch=self.k[0]))
        new(d/"evidence.json",{path.name:dict(sha256=p.digest(path))})
        self.ref = dict(init=str(path),sha256=p.digest(path),run=d.name,owner=label,
                        weights=p.model_hash(self.h.model),config=p.digest(d/"config.json"),
                        evidence=p.digest(d/"evidence.json"))
        self.group = {}
        batch = [dict(r,supports=["s"]) for r in rows(768)]
        for panel,subset in [(p.HOLD["select"],batch[:576]),(p.HOLD["recheck"],batch[:576]),
                             (p.ANCHOR,batch[576:])]:
            target = self.root/(panel+".jsonl")
            target.write_text(panel)
            self.group[panel] = subset,p.digest(target)
        for obj,name,value in ((st,"RUNS",d.parent),(st,"roster",lambda:None),(st,"precheck",lambda c:None),
             (st,"manifest",lambda n:self.root/(n+".jsonl")),(st.fr,"manifest",lambda n:self.group[n]),
             (st,"accepted",lambda:{self.k:self.ref}),(p,"cache_parents",lambda ids,s:None),
             (p,"LOCK",{v:self.group[v][1] for v in p.HOLD.values()}),(p,"ANCHOR_SHA",self.group[p.ANCHOR][1])):
            m = patch.object(obj,name,value)
            m.start()
            self.addCleanup(m.stop)

    def config(self,stage):
        job = p.plan(stage,*self.k)
        files = {str(st.manifest(v)):self.group[v][1] for v in sorted(job["panels"])}
        return dict(job,**st.COMMON,commit="code",source_hash="hash",source_dir="src",soft_limit=1580,
                    parents=[*range(6),"parent"],init=self.ref["init"],init_sha256=self.ref["sha256"],
                    manifests=files)

    def test_admission(self):
        c = self.config("select")
        rows = [v for f in c["manifests"] for v in self.group[Path(f).stem][0]]
        self.assertEqual(p.check_lock(c,rows),[(p.ANCHOR,i) for i in range(192)]+
                         [(p.HOLD["select"],i) for i in range(576)])
        changed = deepcopy(rows)
        changed[0],changed[1] = changed[1],changed[0]
        self.assertRaises(ValueError,p.check_lock,c,changed)
        for change in (dict(k=64),dict(routes=["wide","div"]),dict(micro_eval=1),dict(stride=2),
                       dict(fit_owner="other"),dict(fit_choice="unused"),dict(require_cache=False),
                       dict(init_sha256="wrong"),dict(parents=[]),dict(panels=["a6_select"])):
            self.assertRaises(ValueError,p.precheck,dict(c,**change))
        Path(c["init"]).write_bytes(b"other")
        self.assertRaises(ValueError,p.precheck,c)

    def test_recheck(self):
        choice = self.root/sc.RECEIPT
        new(choice,{})
        c = dict(self.config("recheck"),fit_choice=str(choice),fit_choice_sha256=p.digest(choice))
        allow = {}
        with patch.object(sc,"audit_receipt",return_value=dict(evaluations=allow)):
            self.assertRaisesRegex(ValueError,"unselected",p.precheck,c)
            allow[c["label"]] = c["init_sha256"]
            p.precheck(c)
            self.assertRaises(ValueError,p.precheck,dict(c,fit_choice_sha256="stale"))

    def test_replay(self):
        c = self.config("select")
        row = self.group[p.ANCHOR][0][0]
        slots = [dict(z=torch.arange(16),idx=torch.tensor([g[0] for g in sc.POOL]),sources=sc.POOL,
                      meta=dict(name="pool",grid=[4,4],hw=[16,16],k=16)),
                 dict(z=torch.arange(16),idx=torch.arange(16),sources=[[j] for j in range(16)],
                      meta=dict(name="wide",hw=[16,16],k=16))]
        anchor = st.fr.sha([row["view_id"],"wide",["v"],[row["questions"][f]["question_id"]
                            for f in p.SINGLES],[50]*3,p.slot_info(slots)])
        with patch.object(p,"check_lock",return_value=[(p.ANCHOR,0)]), \
             patch.object(st,"anchors",return_value=[anchor]),patch.object(p,"inputs",return_value=slots), \
             patch.object(p,"frozen_init",return_value=self.h.model),patch.object(p,"note"), \
             patch.object(p.torch.cuda,"max_memory_allocated",return_value=0):
            result = p.evaluate(self.h,[row],c,self.root,p.time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],3)
            items = list(map(json.loads,(self.root/"pred.jsonl").read_text().splitlines()))
            self.assertEqual([v["field"] for v in items],list(p.SINGLES))
            for v in items:
                self.assertEqual((v["route"],v["kq"],v["kr"]),("wide",16,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)
            changed = self.root/"bad"
            changed.mkdir()
            slots[1]["z"][0] = -1
            self.assertRaisesRegex(ValueError,"features",p.evaluate,self.h,[row],c,changed,p.time.monotonic())
            self.ref["weights"] = "wrong"
            self.assertRaisesRegex(ValueError,"loaded model",p.evaluate,self.h,[row],c,changed,p.time.monotonic())
