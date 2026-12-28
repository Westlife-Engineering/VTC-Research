"""DScale4 worker checks. The optional real-data check reads only train records."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from lt import continuation, learn, view_fork as vf
from lt.data import load_rows
from lt.worker import put, seed_all


def resolved(arch,arm):
    parent, old, files = vf.sf.locked_parent(arch)
    return dict(old, epochs=1, require_cache=True, save_steps=[480,576,672],
                label=f"DScale4-{arm}-{arch}", panels=[vf.PANEL], view_arm=arm,
                parents=[parent.name,*old["parents"]],
                manifests={str(vf.ROOT/"manifests"/(vf.PANEL+".jsonl")):vf.vd.REPLAY},
                view_fork=str(parent/"step-00384.pt"), **vf.vd.settings(arm),
                view_fork_sha256=files["step-00384.pt"]["sha256"])


@unittest.skipUnless(os.environ.get("DSCALE4_CHECK_TRAIN") == "1", "requires locked train files")
class TrainFiles(unittest.TestCase):
    def test_locks(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        streams = {}
        for arch in vf.st.ORIGINAL:
            parent, _, _ = vf.sf.locked_parent(arch)
            prior = vf.parent_inputs(parent)
            for arm in vf.ARMS:
                c = resolved(arch,arm)
                rows = load_rows(next(iter(c["manifests"])))
                state,order,meta,suffix = vf.prepare(c,rows)
                self.assertEqual(len(order),5376)
                self.assertEqual(state["step"],384)
                self.assertEqual(meta["identity"]["shared_objects"],2304)
                model = learn.Adapter(arch)
                opt,sched = vf.optimizer(model,c["lr"])
                model.load_state_dict(state["weights"])
                opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["scheduler"])
                self.assertTrue(vf.st.identical(opt.state_dict(),state["opt"]))
                self.assertTrue(vf.st.identical(sched.state_dict(),state["scheduler"]))
                self.assertTrue(vf.st.identical(model.state_dict(),state["weights"]))
                self.assertEqual(learn.model_hash(model),meta["origin"]["weights"])
                self.assertEqual(state["gpu"].numel(),16)
                digest = vf.vd.rows_hash(order)
                self.assertEqual(streams.setdefault(arm,digest),digest)
                for row,item in zip(suffix,order[3072:],strict=True):
                    previous = prior[item["view_id"]]
                    self.assertEqual(previous["qids"], item["qids"])
                    self.assertEqual(previous["route"] != item["route"],arm.startswith("route_"))
                    self.assertEqual(previous["supports"] != item["supports"],arm=="support2")
                    self.assertEqual(vf.selected(row,item)["support_group_ids"],
                                     [row["support_group_ids"][int(arm=="support2")]])
                print(arch,arm,digest,meta["origin"]["weights"],meta["identity"]["transformed"],flush=True)
        self.assertEqual(len(set(streams.values())),4)
        for change in (dict(lr=1e-5),dict(epochs=2),dict(slots=[1]),dict(save_steps=[672]),
                       dict(view_fork_sha256="0"*64),dict(parents=[]),dict(manifests={}),
                       dict(view_arm="replay"),dict(routes=["pool"]),dict(require_cache=False),
                       dict(scale_fork=c["view_fork"]),dict(panels=["scale_new_2304"])):
            with self.assertRaises(ValueError):
                vf.precheck(dict(c,**change))
        rows.reverse()
        with self.assertRaisesRegex(ValueError,"worker rows"):
            vf.prepare(c,rows)


# Reuse the CPU-only tiny model and slot factory used to verify DScale3.
try:
    from test_scale_fork import FakeHost, Tiny, fake_inputs, fixture
except ImportError:
    from tests.test_scale_fork import FakeHost, Tiny, fake_inputs, fixture


class Host(FakeHost):
    def images(self,row,slots,must_hit):
        assert slots in ([0],[1]) and must_hit
        self.hits += 2
        return row["group_id"],slots[0]


def slots(pair,route,k,c,m):
    i, ref = pair
    a,b = fake_inputs(i,route,k,c,m)
    a["z"].fill_(ref)
    b["z"].add_(vf.vd.ROUTES.index(route) + (ref if route=="global" else 0))
    return a,b


def sample(i):
    r = fixture(i)
    r.update(support_view_ids=["ref","ref2"],support_group_ids=["s","s2"],
             supports=["img","img2"],support_sha256s=["h","h2"])
    for q in r["questions"].values():
        q["semantic_answer"] = q["letters"][q["target"]]
    return r


class Synthetic(unittest.TestCase):
    def test_guards(self):
        before = dict(i=0,qids=["A"],view_id="v",route="global",supports=["a"],lengths=[1],
                      slots=[dict(feature_sha256="a"),dict(feature_sha256="b")])
        after = deepcopy(before)
        after["supports"] = ["ref2"]
        with self.assertRaisesRegex(ValueError,"reference input drift"):
            vf.compare_views("support2",after,before)
        after["slots"][0]["feature_sha256"]="new"
        self.assertEqual(vf.compare_views("support2",after,before)["changed_queries"],0)
        with self.assertRaisesRegex(ValueError,"parent pairing"):
            vf.compare_views("options",after,before)
        with self.assertRaisesRegex(ValueError,"unchanged query"):
            vf.compare_views("route_plus",dict(before,route="div"),before)
        after = deepcopy(before)
        after["slots"][1]["feature_sha256"]="new"
        with self.assertRaisesRegex(ValueError,"unexpected query drift"):
            vf.compare_views("options",after,before)

    def test_forks_and_resume(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=vf.ROOT/"scores")))
            for module in (vf,continuation):
                stack.enter_context(patch.object(module,"ROOT",root))
            stack.enter_context(patch.multiple(vf,FORK=3,END=6,SAVES=[5,6]))
            stack.enter_context(patch.object(learn,"frozen_init",lambda c,h:Tiny()))
            stack.enter_context(patch.object(learn,"inputs",slots))
            for name,value in (("get_rng_state",torch.zeros(16,dtype=torch.uint8)),
                               ("set_rng_state",None),("synchronize",None),("max_memory_allocated",0)):
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(redirect_stdout(StringIO()))
            parent = root/"runs"/"parent"
            parent.mkdir(parents=True)
            c = dict(action="train", arch="m512", fields=list(vf.SINGLES), slots=[0], k=64, ref_k=[16],
                     routes=vf.fit.ROUTES, lr=1e-4, objects_per_step=8, soft_limit=1580,
                     save_steps=[5,6], source_hash="fixture",parents=["parent"],label="view",
                     source_dir=str(root),panels=[vf.PANEL],manifests={"replay":"fixture"})
            rows = [sample(i) for i in range(24)]
            seed_all(42)
            result = learn.train(Host(),rows,c,parent,time.monotonic())
            path = parent/"step-00003.pt"
            c.update(view_fork=str(path),view_fork_sha256=vf.digest(path))
            original = vf.digest(path)

            def prepare(cfg,selected):
                state = torch.load(path,map_location="cpu",weights_only=False)
                suffix = deepcopy(selected)
                if cfg["view_arm"] == "options":
                    for row in suffix:
                        for q in row["questions"].values():
                            q["target"]=(q["target"]+1)%len(q["letters"])
                            q["option_ids"]=dict(zip(q["letters"],q["letters"][-1:]+q["letters"][:-1]))
                            q["prompt"]+="!"
                stream = learn.stream(rows,c) + learn.stream(suffix,cfg)
                meta = dict(panel=vf.PANEL,origin=dict(weights=result["model_hash"]),identity={})
                return state,stream,meta,suffix
            stack.enter_context(patch.object(vf,"prepare",prepare))

            def run(name,config):
                out = root/"runs"/name
                out.mkdir()
                seed_all(13)
                host = Host()
                info = vf.train(host,rows,config,out,time.monotonic())
                info.update(items=len(rows),cache_hits=host.hits,cache_writes=0,wall_s=10,peak_bytes=0)
                put(out,"config.json",config)
                put(out,"result.json",info)
                return out,info

            for arm in vf.ARMS:
                cfg = dict(c,view_arm=arm,**vf.vd.settings(arm))
                full,info = run(arm,cfg)
                self.assertTrue(info["complete"])
                self.assertEqual(info["changes"]["changed_queries"],dict(options=0,support2=8).get(arm,24))
                self.assertEqual(info["changes"]["changed_refs"],24 if arm=="support2" else 0)
                self.assertEqual(info["changes"]["changed_type"],24 if arm=="options" else 0)
                self.assertEqual(info["changes"]["changed_routes"],24 if "route" in arm else 0)
                self.assertEqual(info["training_routes"],dict.fromkeys(vf.vd.ROUTES,8))
                self.assertEqual([v["step"] for v in vf.st.read(full/"fork_delta.json")["saved"]],[5,6])
            before,info = run("partial",dict(cfg,soft_limit=1))
            self.assertEqual(info["step"],4)
            put(before,"request.json",dict(config_sha256=vf.digest(before/"config.json")))
            put(before,"exit.json",dict(rc=75,status="incomplete",seconds=11))
            resume = before/"step-00004.pt"
            event = dict(saved=resume.name,model=info["model_hash"],sha256=vf.digest(resume))
            (before/"stdout.log").write_text(json.dumps(event)+"\n")
            cfg = dict(cfg,parents=["parent","partial"],resume=str(resume),resume_sha256=vf.digest(resume))
            after,done = run("after",cfg)
            self.assertTrue(done["complete"])
            def final(d):
                return torch.load(d/"step-00006.pt",map_location="cpu",weights_only=False)
            self.assertTrue(vf.st.identical(final(full),final(after)))
            self.assertEqual(vf.digest(path),original)
            put(after,"exit.json",dict(rc=0,status="passed",seconds=11))
            src = root/"lt"
            src.mkdir()
            modules = ("view_fork","view_diversity","scale_fork","schedule_train",
                       "continuation","supervision_ledger","data_build")
            for name in modules:
                (src/(name+".py")).touch()
            put(root,"sha256.json",{"lt/"+n+".py":vf.digest(src/(n+".py")) for n in modules})

            def receipt(d,config,complete):
                files = {p.name:dict(sha256=vf.digest(p)) for p in d.iterdir()}
                log = [json.dumps(dict(saved=r["file"],model=r["model"],sha256=r["sha256"]))
                       for r in vf.st.read(d/"fork_delta.json")["saved"]]
                return dict(run=d.name,files={}),files,log

            stack.enter_context(patch.multiple(vf,REF_VIEWS=1,REF_OBJECTS=1,OPTION_COUNTS=(24,24,24)))
            stack.enter_context(patch.object(vf,"precheck",return_value=(parent,c,None)))
            stack.enter_context(patch.object(vf.sf,"manifest",return_value=rows))
            stack.enter_context(patch.object(vf.fit,"receipt",receipt))
            stack.enter_context(patch.object(vf.sl,"training",return_value=rows))
            stack.enter_context(patch.dict(vf.fit.PARAMS,m512=done["trainable"]))
            summary,evidence,history,book,own = vf.audit(after)
            self.assertEqual([v["step"] for v in history],list(range(1,7)))
            self.assertEqual((summary["measured_changes"],summary["steps"],summary["full_steps"]),(3,3,6))
            self.assertEqual((summary["changed_vis"],summary["events"],evidence["full_exposure"]["events"]),
                             (24,24,48))
            self.assertEqual(book.summary()["visual_inputs"],own.summary()["visual_inputs"])
            self.assertEqual(set(evidence["checkpoints"]),{4,5,6})
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("bad",dict(cfg,resume_sha256="0"*64))
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("cross",dict(cfg,view_arm="route_plus",**vf.vd.settings("route_plus")))
            _,order,_,suffix = prepare(cfg,rows)
            with self.assertRaisesRegex(ValueError,"candidate drift"):
                vf.exposure(full,rows,suffix,order,3,6,list(range(1,10)),"options",vf.parent_inputs(parent))


if __name__ == "__main__":
    unittest.main()
