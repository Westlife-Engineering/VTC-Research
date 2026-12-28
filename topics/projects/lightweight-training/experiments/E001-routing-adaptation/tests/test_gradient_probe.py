"""CPU-only A10 admission and replay tests using synthetic checkpoints."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as fp, gradient_probe as gp, rate_probe as rp
from lt.records import new
from test_scale_probe import Host, rows


class GradientProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.root = Path(tmp.name)
        lock = d/"scores/a10-prereg"
        lock.mkdir(parents=True)
        spec, plan = lock/"a10-train.json", lock/"NULL-GRADIENT-EVAL.md"
        new(spec,{})
        plan.write_text("synthetic")
        for obj,k,v in ((gp,"ROOT",d),(rp,"ROOT",d),(gp,"TRAIN_SHA",gp.digest(spec)),
                        (gp,"PLAN_SHA",gp.digest(plan)),(gp.ng,"precheck",lambda c:dict(stream="S"))):
            stub = patch.object(obj,k,v)
            stub.start()
            self.addCleanup(stub.stop)
        parent = d/"runs/synthetic"
        parent.mkdir(parents=True)
        init = parent/"step-00096.pt"
        init.write_bytes(b"snapshot")
        trace = parent/gp.ng.TRACE
        trace.write_bytes(b"gradients")
        c = self.c = dict(gp.plan("select","m512","negative",96), manifests=rp.expected("select"),
            start=0, stop=None, stride=1, side=448, taps=[16], ref_k=[16], slots=[0],
            model_revision=gp.REVISION, dataset_revision=gp.REAL, precision="BF16 host / FP32 adapter",
            attention="sdpa", timeout_seconds=1740, init=str(init), init_sha256=gp.digest(init),
            parents=[parent.name], env_hash="env", commit="commit", source_dir="src", source_hash="code",
            soft_limit=1580)
        new(parent/"config.json",dict(c, action="train", label=c["fit_owner"], null_gradient="negative"))
        new(parent/"result.json",dict(initial_step=0,step=384,complete=True,stream="S",
                                     null_gradient="negative",gradient_sha256=gp.digest(trace)))
        new(parent/"exit.json",dict(status="passed"))
        new(parent/"evidence.json",{f.name:dict(sha256=gp.digest(f)) for f in parent.iterdir()})

    def test_grid_and_gate(self):
        self.assertEqual(inspect.getsource(rp.evaluate),inspect.getsource(fp.evaluate))
        labels = {gp.plan("select",a,m,t)["label"] for a in gp.NETS for m in gp.MODES for t in gp.STEPS}
        self.assertEqual(len(labels),32)
        gp.precheck(self.c)
        for args in (("recheck","m128","negative",96),("recheck","t320","original",96),
                     ("select","t320","both",24),("select","t320","both",96.0)):
            with self.assertRaises(ValueError):
                gp.plan(*args)
        for change in (dict(fit_choice="bad"),dict(fit_step=288),dict(k=16),dict(start=False),
                       dict(gradient_mode="positive"),dict(slots=[1]),dict(rate_probe="bad"),
                       dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(require_cache=False),
                       dict(manifests=dict(reversed(list(self.c["manifests"].items())))),
                       dict(soft_limit=1600),dict(init_sha256="bad")):
            with self.subTest(change=change),self.assertRaises(ValueError):
                gp.precheck(dict(self.c,**change))
        Path(self.c["init"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            gp.precheck(self.c)

    def test_panels_and_restoration(self):
        batch = rows(768)
        gate = rp.precheck
        tags = gp.check_lock(self.c,batch)
        self.assertEqual(tags,[("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        for change in (dict(group_id="0"),dict(visibility="visible"),dict(support_group_ids=["0"])):
            with self.assertRaises(ValueError):
                gp.check_lock(self.c,batch[:-1]+[dict(batch[-1],**change)])
        self.assertIs(rp.precheck,gate)

    def test_recheck_replay(self):
        from lt import gradient_choice as gc
        choice = self.root/gc.RECEIPT
        new(choice,{})
        c = dict(self.c,**gp.plan("recheck","m512","negative",96),manifests=rp.expected("recheck"),
                 fit_choice=str(choice),fit_choice_sha256=gp.digest(choice))
        todo, host = {}, Host()
        slots = [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[]) for n in (16,64)]
        gate = rp.precheck
        with patch.object(gc,"audit_receipt",return_value=dict(evaluations=todo)), \
             patch.object(rp,"inputs",return_value=slots),patch.object(rp,"frozen_init",return_value=host.model), \
             patch.object(rp,"note"),patch.object(torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(rp,"SIZE",12):
            with self.assertRaisesRegex(ValueError,"unselected"):
                gp.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            result = gp.evaluate(host,rows(12),c,self.root,rp.time.monotonic())
            self.assertIs(rp.precheck,gate)
            self.assertEqual(result["fit_probe"],gp.VERSION)
            self.assertTrue(result["complete"])
            self.assertEqual(result["predictions"],36)
            data = [json.loads(line) for line in (self.root/"pred.jsonl").read_text().splitlines()]
            for j,v in enumerate(data):
                self.assertEqual(v["route"],fp.ROUTES[j//3%3])
                self.assertEqual(v["field"],fp.SINGLES[j%3])
                self.assertEqual((v["first_id"],v["kq"],v["kr"]),(0,64,[16]))
                self.assertAlmostEqual(v["ce"],.31326169+v["target"],places=6)

    def test_checked_reader(self):
        import gzip
        from types import SimpleNamespace
        from lt import gradient_choice as gc
        from lt.score_io import NONE
        d, host = self.root, Host()
        src = d/"src"
        src.mkdir()
        (src/"lt").symlink_to(Path(gp.__file__).parent)
        modules = ("gradient_probe","null_gradient","rate_probe","continuation","fit_probe",
                   "learn","host","routes","scale_probe","worker")
        new(src/"sha256.json",{"lt/"+m+".py":gp.digest(src/"lt"/(m+".py")) for m in modules})
        choice = d/gc.RECEIPT
        new(choice,{})
        k = ("m512","negative",96)
        c = dict(self.c,**gp.plan("recheck",*k),manifests=rp.expected("recheck"),source_dir=str(src),
                 fit_choice=str(choice),fit_choice_sha256=gp.digest(choice))
        new(d/"config.json",c)
        batch = rows(12)
        for row in batch:
            for f,q in row["questions"].items():
                ids = ["No","Yes"] if f == "vis" else [NONE,"one","two"]
                letters = list("ABC"[:len(ids)])
                target = int(row["visibility"]=="visible")
                q.update(answer=letters[target],letters=letters,option_ids=dict(zip(letters,ids)),target=target)
        host.pack = lambda slots,q,m:(list(range(82)),torch.zeros(3,82),list(range(len(q["letters"]))),
                                      [(0,16),(17,81)])
        def inputs(_,route,*args):
            return [dict(z=torch.arange(n),idx=torch.arange(n),meta=dict(name=name,k=n),sources=[])
                    for n,name in ((16,"pool"),(64,route))]
        saved = gc.sc.sp.plan
        with patch.object(gc,"audit_receipt",return_value=dict(evaluations={c["label"]:c["init_sha256"]})), \
             patch.object(rp,"inputs",inputs),patch.object(rp,"frozen_init",return_value=host.model), \
             patch.object(rp,"note"),patch.object(torch.cuda,"max_memory_allocated",return_value=0), \
             patch.object(rp,"SIZE",len(batch)):
            result = gp.evaluate(host,batch,c,d,rp.time.monotonic())
            new(d/"result.json",dict(result,items=len(batch),cache_hits=2*len(batch),cache_writes=0))
            ledger = {"pred.jsonl":dict(sha256=gp.digest(d/"pred.jsonl"))}
            new(d/"evidence.json",ledger)
            locks = {}
            with gzip.open(d/"layouts.jsonl.gz","rt") as stream:
                for row,line in zip(batch,stream,strict=True):
                    item = json.loads(line)
                    trace = gc.fr.sha([row["view_id"],item["route"],row["support_view_ids"],
                                       [row["questions"][f]["question_id"] for f in fp.SINGLES],[82]*3,item["slots"]])
                    locks[row["view_id"]] = trace,tuple(item["positions"])
            point = dict(run=Path(c["init"]).parent.name,file=c["init_sha256"],model=result["weights"])
            args = d,"recheck",k,locks,choice
            tok = SimpleNamespace(decode=lambda token,**kw:"A")
            with patch.object(gc.fr,"receipt",return_value=(c,ledger)), \
                 patch.object(gc.fr,"manifest",return_value=(batch,fp.LOCK["a6_recheck"])), \
                 patch.object(gc.fr,"positions",return_value=(item["positions"][0],82)), \
                 patch.object(gc.fr,"tokenizer",return_value=tok):
                data,meta = gc.new_run(*args,point)
                self.assertEqual(meta["weights"],point["model"])
                parts,audit = gc.decompose(d,"a6_recheck",batch,data["a6_recheck"])
                self.assertEqual(parts.shape,(12,8))
                self.assertLess(audit["max_error"],1e-14)
                with self.assertRaisesRegex(ValueError,"checkpoint provenance"):
                    gc.new_run(*args,dict(point,model="changed"))
                locks[batch[0]["view_id"]] = "shifted"
                with self.assertRaisesRegex(ValueError,"drift"):
                    gc.new_run(*args,point)
        self.assertIs(gc.sc.sp.plan,saved)
