"""A12 admission, synthetic CPU replay and evidence reader."""
import gzip
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as fp, peak_probe as pp, peak_choice as pc, rate_probe as rp
from lt.records import new
from lt.score_io import NONE
from test_scale_probe import Host, rows


class PeakProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.root = Path(tmp.name)
        lock = d/"scores/a12-prereg"
        lock.mkdir(parents=True)
        exp = Path(pp.__file__).parents[1]
        for source in ("configs/a12-train.json","records/PEAK-EVAL.md"):
            (lock/Path(source).name).write_bytes((exp/source).read_bytes())
        parent = d/"runs/synthetic"
        parent.mkdir(parents=True)
        init = parent/"step-00096.pt"
        init.write_bytes(b"snapshot")
        new(parent/"stream.json",[])
        stream = pp.digest(parent/"stream.json")
        for obj,k,v in ((pp,"ROOT",d),(rp,"ROOT",d),(pp,"STREAM",stream)):
            stub = patch.object(obj,k,v)
            stub.start()
            self.addCleanup(stub.stop)
        spec = pp.read(lock/"a12-train.json")
        job, = [j for j in spec["jobs"] if j["label"] == "A12-fast-m512"]
        common = dict(start=0,stop=None,stride=1,side=448,taps=[16],ref_k=[16],slots=[0],
                      model_revision=pp.REVISION,dataset_revision=pp.REAL,precision="BF16 host / FP32 adapter",
                      attention="sdpa",timeout_seconds=1740,env_hash="env",commit="code",
                      source_dir="src",source_hash="code",soft_limit=1580)
        self.k = ("m512","warm_cosine","fast",96)
        self.c = dict(pp.plan("select",*self.k),**common,manifests=rp.expected("select"),
                      init=str(init),init_sha256=pp.digest(init),parents=[parent.name])
        new(parent/"config.json",dict(common,**spec["common"],**job,
            manifests={str(d/"manifests/a2_original_3072.jsonl"):fp.DATA["a2_original_3072"][1]}))
        new(parent/"result.json",dict(initial_step=0,step=384,total_steps=384,complete=True,stream=stream))
        new(parent/"exit.json",dict(status="passed"))
        new(parent/"evidence.json",{f.name:dict(sha256=pp.digest(f)) for f in parent.iterdir()})

    def test_gates(self):
        self.assertEqual(inspect.getsource(rp.evaluate),inspect.getsource(fp.evaluate))
        labels = {pp.plan("select",a,"warm_cosine",m,t)["label"]
                  for a in pp.NETS for m in pp.MODES[1:] for t in pp.STEPS}
        self.assertEqual(len(labels),12)
        for stage,a,s,m,t in (("select","m512","constant","fast",384),("recheck","m512","constant","fast",192),
              ("select","t320","warm_cosine","base",96),("select","m128","warm_cosine","fast",96),
              ("select","m512","warm_cosine","slow",288),("select","m512","warm_cosine","slow",96.0)):
            with self.assertRaises(ValueError):
                pp.plan(stage,a,s,m,t)
        self.assertEqual(pp.plan("recheck","t320","constant","fast",384)["fit_owner"],"A7-fast-t320")
        pp.precheck(self.c)
        for change in (dict(fit_choice="bad"),dict(fit_step=288),dict(k=16),dict(start=False),
                       dict(peak_mode="slow"),dict(slots=[1]),dict(rate_probe="bad"),
                       dict(manifests=rp.expected("recheck")),dict(parents=[]),dict(require_cache=False),
                       dict(manifests=dict(reversed(list(self.c["manifests"].items())))),
                       dict(soft_limit=1600),dict(init_sha256="bad")):
            with self.subTest(change=change),self.assertRaises(ValueError):
                pp.precheck(dict(self.c,**change))
        batch = rows(768)
        gate = rp.precheck
        tags = pp.check_lock(self.c,batch)
        self.assertEqual(tags,[("a6_select",j) for j in range(576)]+[(rp.ANCHOR,j) for j in range(192)])
        with self.assertRaises(ValueError):
            pp.check_lock(self.c,batch[:-1]+[dict(batch[-1],group_id="0")])
        self.assertIs(rp.precheck,gate)
        Path(self.c["init"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            pp.precheck(self.c)

    def test_new_recheck_from_old_training(self):
        exp = Path(pp.__file__).parents[1]
        lock = self.root/"scores/prior"
        lock.mkdir()
        for source in ("configs/a7-train.json","configs/a8-warm.json","configs/a8-fork.json",
                       "records/RATE-GRID.md","records/SCHEDULE-EVAL.md"):
            (lock/Path(source).name).write_bytes((exp/source).read_bytes())
        choice = self.root/pc.RECEIPT
        new(choice,{})
        old = Path(self.c["init"]).parent
        base = pp.read(old/"config.json")
        with patch.object(rp,"LOCK_DIR",lock),patch.object(rp,"SCHEDULE_DIR",lock):
            for s,m,t,spec in (("constant","slow",384,"a7-train"),("warm_cosine","base",192,"a8-warm")):
                recipe = pp.plan("recheck","m512",s,m,t)
                parent = self.root/"runs"/recipe["fit_owner"]
                parent.mkdir()
                cfg = pp.read(lock/(spec+".json"))
                job, = [j for j in cfg["jobs"] if j["label"] == parent.name]
                actual = {k:v for k,v in base.items() if k not in ("schedule","tail_steps","warmup_steps")}
                new(parent/"config.json",{**actual,**cfg["common"],**job})
                for file in ("stream.json","result.json","exit.json"):
                    new(parent/file,pp.read(old/file))
                init = parent/f"step-{t:05d}.pt"
                init.write_bytes(b"old training")
                new(parent/"evidence.json",{f.name:dict(sha256=pp.digest(f)) for f in parent.iterdir()})
                c = dict(self.c,**recipe,manifests=rp.expected("recheck"),fit_choice=str(choice),
                         fit_choice_sha256=pp.digest(choice),init=str(init),init_sha256=pp.digest(init),
                         parents=[parent.name])
                with patch.object(pc,"audit_receipt",return_value=dict(evaluations={c["label"]:c["init_sha256"]})):
                    pp.precheck(c)
                    with self.assertRaisesRegex(ValueError,"choice digest"):
                        pp.precheck(dict(c,fit_choice_sha256="changed"))
                    with self.assertRaisesRegex(ValueError,"unselected"):
                        pp.precheck(dict(c,init_sha256="changed"))

    def test_checked_reader(self):
        d,host = self.root,Host()
        src = d/"src"
        src.mkdir()
        (src/"lt").symlink_to(Path(pp.__file__).parent)
        modules = ("peak_probe","peak_choice","rate_training","rate_probe","continuation","fit_probe",
                   "learn","host","routes","scale_probe","worker")
        new(src/"sha256.json",{"lt/"+m+".py":pp.digest(src/"lt"/(m+".py")) for m in modules})
        choice = d/pc.RECEIPT
        new(choice,{})
        c = dict(self.c,**pp.plan("recheck",*self.k),manifests=rp.expected("recheck"),source_dir=str(src),
                 fit_choice=str(choice),fit_choice_sha256=pp.digest(choice))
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
        todo = {}
        def audit(path):
            self.assertEqual(pc.rg.VERSION,rp.VERSION)
            return dict(evaluations=todo)
        with patch.object(pc,"audit_receipt",audit), patch.object(rp,"inputs",inputs), \
             patch.object(rp,"frozen_init",return_value=host.model),patch.object(rp,"note"), \
             patch.object(torch.cuda,"max_memory_allocated",return_value=0),patch.object(rp,"SIZE",len(batch)):
            with self.assertRaisesRegex(ValueError,"unselected"):
                pp.precheck(c)
            todo[c["label"]] = c["init_sha256"]
            result = pp.evaluate(host,batch,c,d,rp.time.monotonic())
            self.assertEqual(result["predictions"],36)
            new(d/"result.json",dict(result,items=len(batch),cache_hits=2*len(batch),cache_writes=0))
            ledger = {"pred.jsonl":dict(sha256=pp.digest(d/"pred.jsonl"))}
            new(d/"evidence.json",ledger)
            locks = {}
            with gzip.open(d/"layouts.jsonl.gz","rt") as stream:
                for row,line in zip(batch,stream,strict=True):
                    item = json.loads(line)
                    trace = pc.fr.sha([row["view_id"],item["route"],row["support_view_ids"],
                                       [row["questions"][f]["question_id"] for f in fp.SINGLES],[82]*3,item["slots"]])
                    locks[row["view_id"]] = trace,tuple(item["positions"])
            args = d,"recheck",self.k,locks,choice
            tok = SimpleNamespace(decode=lambda token,**kw:"A")
            with patch.object(pc.fr,"receipt",return_value=(c,ledger)), \
                 patch.object(pc.fr,"manifest",return_value=(batch,fp.LOCK["a6_recheck"])), \
                 patch.object(pc.fr,"weight",return_value=(result["weights"],c["init_sha256"])) as weight, \
                 patch.object(pc.fr,"positions",return_value=(item["positions"][0],82)), \
                 patch.object(pc.fr,"tokenizer",return_value=tok):
                data,meta = pc.new_run(*args)
                self.assertEqual(meta["weights"],result["weights"])
                parts,audit = pc.gc.decompose(d,"a6_recheck",batch,data["a6_recheck"])
                self.assertEqual(parts.shape,(12,8))
                self.assertLess(audit["max_error"],1e-14)
                weight.return_value = ("changed",c["init_sha256"])
                with self.assertRaisesRegex(ValueError,"incorrect checkpoint"):
                    pc.new_run(*args)
                weight.return_value = (result["weights"],c["init_sha256"])
                with patch.dict(locks,{batch[0]["view_id"]:"shifted"}):
                    with self.assertRaisesRegex(ValueError,"drift"):
                        pc.new_run(*args)
                folder = Path(c["init"]).parent
                for name in ("result.json","exit.json","evidence.json"):
                    (folder/name).unlink()
                new(folder/"result.json",dict(initial_step=0,step=96,total_steps=384,
                                               complete=False,stream=pp.STREAM))
                new(folder/"exit.json",dict(status="incomplete"))
                new(folder/"evidence.json",{f.name:dict(sha256=pp.digest(f)) for f in folder.iterdir()})
                state = dict(arch=c["arch"],step=96,stream=pp.STREAM,weights=host.model.state_dict())
                runs = [folder.name]
                with patch.object(pc,"complete_chain",return_value=({96:result["weights"]},runs)), \
                     patch.object(torch,"load",return_value=state):
                    self.assertEqual(pc.new_run(*args)[1],meta)
                    runs.clear()
                    with self.assertRaisesRegex(ValueError,"segment lineage"):
                        pc.new_run(*args)
