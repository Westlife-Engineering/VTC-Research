"""DScale8 probe gates and fake host. No actual training or evaluation inputs."""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as fp, rate_probe as rp, rate_scale_choice as sc, rate_scale_probe as p
from lt.records import new

try:
    from test_scale_probe import Host, rows
except ModuleNotFoundError:
    from tests.test_scale_probe import Host, rows


class RateScaleProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        plan = root/"scores/dscale8-prereg/RATE-SCALE-EVAL.md"
        plan.parent.mkdir(parents=True)
        plan.write_text("synthetic")
        a7 = root/"scores/a7/rate_choices.json"
        a7.parent.mkdir()
        new(a7,{})
        summary = a7.parent/"summary.json"
        new(summary,dict(outputs={a7.name:p.digest(a7)}))

        def receipt(d,c,complete):
            self.assertEqual(complete, c["scale_mode"] == "new")
            return {},p.read(d/"evidence.json"),[]

        for obj,key,value in ((p,"ROOT",root),(rp,"ROOT",root),(p.sf,"precheck",lambda c:None),
                              (p.fit,"receipt",receipt),(p,"PLAN_SHA",p.digest(plan)),
                              (p.sf,"CHOICE",a7),(p.sf,"CHOICE_SHA",p.digest(a7)),
                              (p,"A7_SUMMARY_SHA",p.digest(summary))):
            stub = patch.object(obj,key,value)
            stub.start()
            self.addCleanup(stub.stop)

    def config(self,a,m,t):
        p0 = p.plan("select",a,m,t)
        parent = self.root/"runs"/p0["label"]
        parent.mkdir(parents=True)
        init = parent/f"step-{t:05d}.pt"
        init.write_bytes(b"snapshot")
        c = dict(p0,manifests=rp.expected("select"),start=0,stop=None,stride=1,side=448,taps=[16],
                 ref_k=[16],slots=[0],model_revision=p.REVISION,dataset_revision=p.REAL,
                 precision="BF16 host / FP32 adapter",attention="sdpa",timeout_seconds=1740,
                 init=str(init),init_sha256=p.digest(init),parents=[parent.name],env_hash=p.fit.ENV,
                 commit="commit",source_dir="src",source_hash="code",soft_limit=1580)
        new(parent/"config.json",dict(c,action="train",label=c["fit_owner"],lr=p.sf.RATES[a],
                                     panels=[f"scale_{m}_2304"],rate_scale_fork_sha256="ancestor"))
        complete = m == "new"
        new(parent/"result.json",dict(initial_step=384,step=672 if complete else 608,complete=complete))
        new(parent/"fork_delta.json",dict(checkpoint="ancestor",saved=[
            dict(step=t,file=init.name,sha256=c["init_sha256"],candidate=True)]))
        new(parent/"evidence.json",{f.name:dict(sha256=p.digest(f)) for f in parent.iterdir()})
        return c

    def test_protocol(self):
        self.assertEqual(inspect.getsource(p.evaluate),inspect.getsource(fp.evaluate))
        self.assertEqual(inspect.getsource(p.check_lock),inspect.getsource(rp.check_lock))
        for a in p.NETS:
            for m in p.MODES:
                c = self.config(a,m,576)
                self.assertEqual(p.precheck(c)["step"],576)
                self.assertEqual(c["label"],f"DScale8-select-{m}-{a}-576")
                self.assertEqual(c["fit_owner"],f"DScale8-{m}-{a}")
        for key in (("select","m512","new",384),("recheck","t320","camera",576),
                    ("recheck","m512","new",672.0),("select","m128","original",480)):
            with self.assertRaises(ValueError):
                p.plan(*key)
        c = self.config("m1536","replay",480)
        for change in (dict(fit_choice="bad"),dict(fit_step=576),dict(k=16),dict(start=1),
                       dict(soft_limit=1600),dict(slots=[1]),dict(routes=["pool","global","div"]),
                       dict(rate_probe=rp.VERSION),dict(init_sha256="bad"),dict(require_cache=False),
                       dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(seed=43),
                       dict(manifests=dict(reversed(list(c["manifests"].items())))),
                       p.plan("select","m1536","new",480)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                p.precheck(dict(c,**change))
        Path(c["init"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"snapshot"):
            p.precheck(c)

    def test_ancestry(self):
        c = self.config("m1536","new",672)
        parent = Path(c["init"]).parent
        config = parent/"config.json"
        config.write_text(json.dumps(dict(p.read(config),lr=.0002)))
        with self.assertRaisesRegex(ValueError,"unmatched"):
            p.precheck(c)
        p.sf.CHOICE.write_text("changed")
        with self.assertRaisesRegex(ValueError,"A7"):
            p.precheck(c)

    def test_panels(self):
        c = self.config("t320","new",480)
        batch = rows(768)
        tags = p.check_lock(c,batch)
        self.assertEqual(tags,[("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        for change in (dict(group_id="0"),dict(visibility="visible"),dict(support_group_ids=["0"])):
            with self.assertRaises(ValueError):
                p.check_lock(c,batch[:-1]+[dict(batch[-1],**change)])

    def test_recheck(self):
        choice = self.root/"scores/select"/sc.RECEIPT
        choice.parent.mkdir()
        new(choice,{})
        c = dict(self.config("m128","replay",480),**p.plan("recheck","m128","replay",480),
                 manifests=rp.expected("recheck"),fit_choice=str(choice),fit_choice_sha256=p.digest(choice))
        todo = {}
        host = Host()
        batch = rows(12)
        for r in batch:
            for f,q in r["questions"].items():
                q["answer"] = q["letters"][q["target"]]
                if f == "vis":
                    q["option_ids"] = {"A":"No","B":"Yes"}

        def slots(route):
            return [dict(z=torch.arange(n),idx=torch.arange(n),meta=dict(name=m,k=n),sources=[])
                    for m,n in (("pool",16),(route,64))]
        with patch.object(sc,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(p,"inputs",side_effect=lambda r,route,*_:slots(route)), \
             patch.object(p,"frozen_init",return_value=host.model), \
             patch.object(p,"note"), patch.object(p.torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(p,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                p.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            result = p.evaluate(host,batch,c,self.root,p.time.monotonic())
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],36)
            self.assertEqual(result["fit_probe"],p.VERSION)
            for j,line in enumerate((self.root/"pred.jsonl").read_text().splitlines()):
                v = json.loads(line)
                self.assertEqual(v["route"],fp.ROUTES[j//3%3])
                self.assertEqual(v["field"],fp.SINGLES[j%3])
                self.assertEqual((v["first_id"],v["kq"],v["kr"]),(0,64,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)

            # Feed the worker's files to the same shared row validator as the scorer.
            d = self.root
            new(d/"config.json",c)
            new(d/"evidence.json",{})
            new(d/"result.json",dict(result,items=12,cache_hits=24,cache_writes=0))
            point = dict(run=Path(c["init"]).parent.name,file=c["init_sha256"],model=result["weights"])
            pos = p.tensor_hash(torch.zeros(3,82))
            locks = {}
            for i,r in enumerate(batch):
                route = fp.ROUTES[i%3]
                trace = sc.fr.sha([r["view_id"],route,r["support_view_ids"],
                                   [r["questions"][f]["question_id"] for f in fp.SINGLES],
                                   [82]*3,p.slot_info(slots(route))])
                locks[r["view_id"]] = (trace,(pos,)*3)
            tok = SimpleNamespace(decode=lambda ids,**kwargs:"A")
            key = ("m128","replay",480)
            with patch.object(sc.fr,"receipt",return_value=(c,{})),patch.object(sc,"source"), \
                 patch.object(sc.fr,"manifest",return_value=(batch,fp.LOCK["a6_recheck"])), \
                 patch.object(sc.fr,"tokenizer",return_value=tok),patch.object(sc.fr,"positions",return_value=(pos,82)):
                arr,meta = sc.new_run(d,"recheck",key,locks,choice,point)
                self.assertAlmostEqual(arr["a6_recheck"]["ce"].mean(),.81326169,places=6)
                self.assertEqual(meta["label"],c["label"])
                locks["0"] = ("changed",(pos,)*3)
                with self.assertRaisesRegex(ValueError,"drift 0"):
                    sc.new_run(d,"recheck",key,locks,choice,point)
