"""DScale7 synthetic continuation, receipt checks and optional train-only CPU preflight."""
from collections import Counter
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from functools import lru_cache
import gzip
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from lt import axis_fork as af, axis_questions as aq, continuation, learn, view_fork as vf
from lt.data import load_rows
from lt.host import AutoProcessor, template
from lt.locks import MODEL, REAL, REVISION, ROOT, digest
from lt.worker import put, seed_all

try:
    from test_axis_questions import sample
    from test_scale_fork import FakeHost,Tiny,fake_inputs
except ImportError:
    from tests.test_axis_questions import sample
    from tests.test_scale_fork import FakeHost,Tiny,fake_inputs


def jobs(name):
    # Read-only counterpart to dispatch.materialize. No registration, source copy or GPU.
    spec = vf.st.read(Path(__file__).resolve().parents[1]/"configs"/(name+"-fork.json"))
    for job in spec["jobs"]:
        c = dict(seed=42,side=448,taps=[16],slots=[0],ref_k=[16],start=0,stop=None,stride=1,
                 soft_limit=1580,k=64,fields=["vis","type","loc","binding"])
        c.update(spec["common"])
        c.update(job)
        c.update(model_revision=REVISION,dataset_revision=REAL,source_hash="cpu",source_dir="cpu",
                 commit="cpu",env_hash=digest(ROOT/"provenance/pip.freeze"),precision="BF16 host / FP32 adapter",
                 attention="sdpa",timeout_seconds=1740,
                 manifests={str(ROOT/"manifests"/(af.PANEL+".jsonl")):af.vd.REPLAY})
        yield c


@unittest.skipUnless(os.environ.get("DSCALE7_CHECK_TRAIN") == "1","requires locked train files")
class Train(unittest.TestCase):
    def test_reject_cross_protocol(self):
        for c in jobs("view"):
            vf.precheck(c)
            with self.assertRaises(ValueError):
                af.precheck(c)
        for c in jobs("axis"):
            with self.assertRaises(ValueError):
                vf.precheck(c)
            with self.assertRaises(ValueError):
                af.sf.precheck(c)
        for delta in (dict(axis_arm="options"),dict(axis_fork_sha256="0"*64),dict(epochs=2),
                      dict(parents=[]),dict(view_fork=c["axis_fork"]),dict(fields=["type"]),
                      dict(lr=1e-5),dict(save_steps=[672]),dict(require_cache=False),dict(slots=[1]),
                      dict(manifests={}),dict(routes=["div"]),dict(panels=["other"])):
            with self.assertRaises(ValueError):
                af.precheck(dict(c,**delta))

    def test_train_inputs(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        proc = AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False)
        tok = proc.tokenizer
        ids = [tok.encode(letter,add_special_tokens=False)[0] for letter in "ABCDEFGHI"]

        @lru_cache(None)
        def packed(prompt,letters):
            raw = template(proc,prompt,1)
            bare = tok.encode(raw,add_special_tokens=False)
            self.assertEqual(bare.count(151655),2)
            for a,v in zip(letters,ids[:len(letters)],strict=True):
                self.assertEqual(tok.encode(raw+a,add_special_tokens=False),bare+[v])
            return len(bare)-2+64+16

        streams,seen = {},Counter()
        for c in jobs("axis"):
            arch,arm = c["arch"],c["axis_arm"]
            seen[arch,arm] += 1
            rows = load_rows(next(iter(c["manifests"])))
            state,order,meta,suffix = af.prepare(c,rows)
            self.assertEqual((state["step"],state["gpu"].numel(),len(order),len(rows)),(384,16,5376,2304))
            model = learn.Adapter(arch)
            opt,sched = vf.optimizer(model,c["lr"])
            for obj,k in ((model,"weights"),(opt,"opt"),(sched,"scheduler")):
                obj.load_state_dict(state[k])
                self.assertTrue(af.st.identical(obj.state_dict(),state[k]))
            self.assertEqual(learn.model_hash(model),meta["origin"]["weights"])
            parent = Path(c["axis_fork"]).parent
            prior = vf.parent_inputs(parent)
            book,own,changes = af.Exposure(),af.Exposure(),Counter()
            for r in af.sl.training(af.sf.PREFIX):
                book.observe(r,prior[r["view_id"]])
            for src,r,item in zip(rows,suffix,order[3072:],strict=True):
                old = prior[item["view_id"]]
                lengths = [packed(q["prompt"],tuple(q["letters"])) for q in
                           (r["questions"][f] for f in af.vd.FIELDS)]
                replay = dict(item,slots=old["slots"],lengths=lengths)
                changes.update(af.compare_views(arm,replay,old))
                rec = af.candidate_record(item,r,ids)
                af.targets(changes,arm,src,rec)
                for ledger in (book,own):
                    ledger.observe(r,replay)
            af.complete(arm,suffix,changes,book,own)
            stream = af.vd.rows_hash(order)
            self.assertEqual(streams.setdefault(arm,stream),stream)
            print(arch,arm,stream,meta["identity"]["transformed"],changes,own.summary(),book.summary(),flush=True)
        self.assertEqual(seen,Counter((a,b) for a in af.st.ORIGINAL for b in af.ARMS))
        self.assertEqual(len(set(streams.values())),4)
        with self.assertRaisesRegex(ValueError,"worker rows"):
            af.prepare(c,rows[::-1])


class Synthetic(unittest.TestCase):
    def test_train_audit_and_resume(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT/"tmp")))
            stack.enter_context(patch.object(continuation,"ROOT",root))
            stack.enter_context(patch.multiple(vf,ROOT=root,FORK=3,END=6,SAVES=[5,6],REF_VIEWS=1,REF_OBJECTS=1))
            stack.enter_context(patch.multiple(af,FORK=3,PACKED=dict.fromkeys(af.PACKED,100)))
            stack.enter_context(patch.object(learn,"frozen_init",lambda c,h:Tiny()))
            stack.enter_context(patch.object(learn,"inputs",fake_inputs))
            for name,value in (("get_rng_state",torch.zeros(16,dtype=torch.uint8)),
                               ("set_rng_state",None),("synchronize",None),("max_memory_allocated",0)):
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(redirect_stdout(StringIO()))
            parent = root/"runs"/"parent"
            parent.mkdir(parents=True)
            c = dict(action="train",arch="m512",fields=list(vf.SINGLES),slots=[0],k=64,ref_k=[16],
                     routes=vf.fit.ROUTES,lr=1e-4,objects_per_step=8,soft_limit=1580,save_steps=[5,6],
                     source_hash="fixture",parents=["parent"],label="axis",source_dir=str(root),
                     panels=[af.PANEL],manifests={"replay":"fixture"})
            rows = [sample(i) for i in range(24)]
            layout = aq.design(24,24)
            seed_all(42)
            result = learn.train(FakeHost(),rows,c,parent,time.monotonic())
            path = parent/"step-00003.pt"
            c.update(axis_fork=str(path),axis_fork_sha256=digest(path))

            def prepare(cfg,source):
                state = torch.load(path,map_location="cpu",weights_only=False)
                suffix = [aq.transform_one(r,p,cfg["axis_arm"]) for r,p in zip(source,layout,strict=True)]
                stream = learn.stream(rows,c) + learn.stream(suffix,cfg)
                meta = dict(panel=af.PANEL,origin=dict(weights=result["model_hash"]),identity={})
                return state,stream,meta,suffix

            def receipt(d,config,complete):
                files = {p.name:dict(sha256=digest(p)) for p in d.iterdir()}
                return dict(run=d.name,files={}),files,(d/"stdout.log").read_text().splitlines()

            stack.enter_context(patch.object(af,"prepare",prepare))
            stack.enter_context(patch.object(af,"precheck",return_value=(parent,c,None)))
            stack.enter_context(patch.object(af.sf,"manifest",return_value=rows))
            stack.enter_context(patch.object(af.fit,"receipt",receipt))
            stack.enter_context(patch.object(af.sl,"training",return_value=rows))
            stack.enter_context(patch.dict(af.fit.PARAMS,m512=result["trainable"]))
            (root/"lt").mkdir()
            modules = ("view_fork","view_diversity","scale_fork","schedule_train","continuation",
                       "supervision_ledger","data_build","axis_fork","axis_questions")
            for name in modules:
                (root/"lt"/(name+".py")).touch()
            put(root,"sha256.json",{"lt/"+n+".py":digest(root/"lt"/(n+".py")) for n in modules})

            def run(name,config):
                out = root/"runs"/name
                out.mkdir()
                seed_all(13)
                host = FakeHost()
                info = af.train(host,rows,config,out,time.monotonic())
                info.update(items=len(rows),cache_hits=host.hits,cache_writes=0,wall_s=10,peak_bytes=0)
                put(out,"config.json",config)
                put(out,"result.json",info)
                put(out,"request.json",dict(config_sha256=digest(out/"config.json")))
                put(out,"exit.json",dict(rc=0 if info["complete"] else 75,seconds=11,
                                         status="passed" if info["complete"] else "incomplete"))
                saves = af.st.read(out/"fork_delta.json")["saved"]
                (out/"stdout.log").write_text("".join(json.dumps(dict(saved=v["file"],model=v["model"],
                                                      sha256=v["sha256"]))+"\n" for v in saves))
                return out,info

            models = set()
            for arm in af.ARMS:
                cfg = dict(c,axis_arm=arm)
                full,info = run(arm,cfg)
                models.add(info["model_hash"])
                self.assertTrue(info["complete"])
                summary,evidence,history,book,own = af.audit(full)
                self.assertEqual((summary["measured_changes"],summary["steps"],summary["full_steps"]),(3,3,6))
                self.assertEqual((book.summary()["events"],own.summary()["events"]),(48,24))
                self.assertEqual(summary["changed_prompts"],24 if arm.startswith("coarse") else 48)
                self.assertEqual(summary["changed_semantics"],0 if arm=="reword" else summary["changed_prompts"])
                self.assertEqual(set(evidence["checkpoints"]),{5,6})
                self.assertEqual(book.summary()["visual_inputs"],own.summary()["visual_inputs"])
            self.assertEqual(len(models),4)
            before,info = run("partial",dict(cfg,soft_limit=1))
            self.assertEqual(info["step"],4)
            resume = before/"step-00004.pt"
            cfg = dict(cfg,parents=["parent","partial"],resume=str(resume),resume_sha256=digest(resume))
            after,done = run("after",cfg)
            self.assertTrue(done["complete"])
            def final(d):
                return torch.load(d/"step-00006.pt",map_location="cpu",weights_only=False)
            self.assertTrue(af.st.identical(final(full),final(after)))
            self.assertEqual(digest(path),c["axis_fork_sha256"])
            summary,evidence,history,book,own = af.audit(after)
            self.assertEqual([v["step"] for v in history],list(range(1,7)))
            self.assertEqual(set(evidence["checkpoints"]),{4,5,6})
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("bad",dict(cfg,resume_sha256="0"*64))
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("cross",dict(cfg,axis_arm="factored"))
            prior = vf.parent_inputs(parent)
            _,order,_,suffix = prepare(cfg,rows)
            rec = af.candidate_record(order[24],suffix[0],list(range(9)))
            rec["candidates"][0]["semantic_field"] = "left_right"
            with self.assertRaisesRegex(ValueError,"changed prompt"):
                af.targets(Counter(),"reword",rows[0],rec)
            with gzip.open(full/"candidates.jsonl.gz","rt") as f:
                menus = list(map(json.loads,f))
            for field,bad in (("semantic_field","fake"),("question_id","moved"),("target",20),("ids",[0])):
                original = deepcopy(menus)
                original[0]["candidates"][0][field] = bad
                with gzip.open(full/"candidates.jsonl.gz","wt") as f:
                    for entry in original:
                        f.write(json.dumps(entry)+"\n")
                with self.assertRaisesRegex(ValueError,"candidate drift"):
                    af.audit(full)
            event = dict(prior["0"],qids=order[24]["qids"],lengths=[101,100,100])
            with self.assertRaisesRegex(ValueError,"question length"):
                af.compare_views("reword",event,prior["0"])
            for pos in (0,1):
                event = deepcopy(prior["0"])
                event["slots"][pos]["feature_sha256"] = "0"*64
                with self.assertRaisesRegex(ValueError,"visual input drift"):
                    af.compare_views("reword",event,prior["0"])
