"""CPU-only DScale3 tests. Real training artifacts are read only if explicitly selected."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lt import continuation, learn, scale_fork as sf
from lt.data import load_rows
from lt.worker import put, seed_all


def resolved(arch,panel):
    parent, old, files = sf.locked_parent(arch)
    return dict(old, epochs=1, require_cache=True, save_steps=[480,576,672],
                label=f"DScale3-{panel.split('_')[1]}-{arch}", panels=[panel],
                parents=[parent.name,*old["parents"]],
                manifests={str(sf.ROOT/"manifests"/(panel+".jsonl")):sf.SUFFIX[panel]},
                scale_fork=str(parent/"step-00384.pt"),
                scale_fork_sha256=files["step-00384.pt"]["sha256"])


@unittest.skipUnless(os.environ.get("DSCALE3_CHECK_TRAIN") == "1", "requires locked train files")
class TrainFiles(unittest.TestCase):
    def test_prefix_inputs(self):
        traces = []
        for arch in sf.st.ORIGINAL:
            d,c,_ = sf.locked_parent(arch)
            history,book = [],sf.sl.Exposure()
            sf.sl.process(d,c,sf.st.read(d/"stream.json"),0,sf.FORK,[sf.fit.LR]*sf.END,history,book,None)
            traces.append(book.summary()["input_trace"])
            self.assertEqual(len(history),384)
            self.assertEqual(len(sf.replay_inputs(d)),3072)
            print(arch,book.summary(),flush=True)
        self.assertEqual(len(set(traces)),1)

    def test_locks(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        for arch in sf.st.ORIGINAL:
            for panel in sf.SUFFIX:
                c = resolved(arch,panel)
                rows = load_rows(next(iter(c["manifests"])))
                state,order,meta = sf.prepare(c,rows)
                self.assertEqual(len(order),5376)
                self.assertEqual([r["i"] for r in order[3072:]],list(range(2304)))
                self.assertEqual(state["step"],384)
                self.assertEqual(meta["identity"]["shared_objects"],0 if panel=="scale_new_2304" else 2304)
                model = learn.Adapter(arch)
                opt,sched = sf.optimizer(model,c["lr"])
                model.load_state_dict(state["weights"])
                opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["scheduler"])
                self.assertTrue(sf.st.identical(opt.state_dict(),state["opt"]))
                self.assertTrue(sf.st.identical(sched.state_dict(),state["scheduler"]))
                self.assertTrue(sf.st.identical(model.state_dict(),state["weights"]))
                self.assertEqual(learn.model_hash(model),meta["origin"]["weights"])
                self.assertEqual(state["gpu"].numel(),16)
                print(arch,panel,meta["identity"],meta["origin"]["weights"],flush=True)
        for change in [dict(lr=1e-5),dict(epochs=2),dict(slots=[1]),dict(save_steps=[672]),
                       dict(scale_fork_sha256="0"*64),dict(parents=[]),dict(manifests={}),
                       dict(init=c["scale_fork"]),dict(routes=["pool"]),dict(require_cache=False),
                       dict(panels=[panel,panel]),dict(panels=["unapproved"])]:
            with self.assertRaises(ValueError):
                sf.precheck(dict(c,**change))
        rows.reverse()
        with self.assertRaisesRegex(ValueError,"worker rows"):
            sf.prepare(c,rows)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "m512"
        self.down = nn.Linear(3,2)
        self.up = nn.Linear(2,9)

    def forward(self,z):
        return self.up(self.down(z).tanh())


class FakeHost:
    writes = hits = 0
    model = nn.Identity().eval()

    def __init__(self):
        self.text = self.tok = self

    def encode(self,letter,add_special_tokens):
        return [ord(letter)-65]

    def images(self,row,slots,must_hit):
        assert must_hit and slots == [0]
        self.hits += 2
        return row["group_id"]

    def pack(self,slots,q,m):
        return m(slots[-1]["z"]), None, list(range(len(q["letters"])))

    def logits(self,batch):
        return torch.stack([v[0][0] for v in batch])


def fake_inputs(i,route,k,c,m):
    def slot(name,n):
        stride = 256//n if name == "pool" else 1
        ids = torch.arange(n)*stride
        return dict(idx=ids, sources=[list(range(j,j+stride)) for j in ids.tolist()],
                    meta=dict(hw=[16,16], k=n, name=name),
                    z=torch.tensor([[i/24.,.7,.2]]).repeat(100,1))
    return [slot("pool",16),slot(route,k)]


def fixture(i):
    def question(n):
        letters = "ABCDEFGHI"[:n]
        return dict(letters=letters,option_ids={a:a for a in letters},target=i%n,
                    prompt=letters,question_id=f"{i}-{n}")
    return dict(group_id=i, view_id=str(i), camera="C1", rgb_sha256=str(i),
                support_view_ids=["ref"], support_group_ids=["r"], support_sha256s=["hash"],
                questions={f:question(n) for f,n in zip(sf.SINGLES,(2,9,5))})


class CPUFixture(unittest.TestCase):
    def test_fork_resume_and_replay(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=sf.ROOT/"scores")))
            for module in (sf,continuation):
                stack.enter_context(patch.object(module,"ROOT",root))
            stack.enter_context(patch.multiple(sf,FORK=3,END=6,SAVES=[5,6]))
            stack.enter_context(patch.object(learn,"frozen_init",lambda c,h:Tiny()))
            stack.enter_context(patch.object(learn,"inputs",fake_inputs))
            for name,value in (("get_rng_state",torch.zeros(16,dtype=torch.uint8)),
                               ("set_rng_state",None),("synchronize",None),("max_memory_allocated",0)):
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(redirect_stdout(StringIO()))
            parent = root/"runs"/"parent"
            parent.mkdir(parents=True)
            c = dict(action="train", arch="m512", fields=list(sf.SINGLES), slots=[0], k=64, ref_k=[16],
                     routes=sf.fit.ROUTES, lr=1e-4, objects_per_step=8, soft_limit=1580,
                     save_steps=[5,6], source_hash="fixture",parents=["parent"],label="replay",
                     source_dir=str(root),panels=["scale_replay_2304"],manifests={"replay":"fixture"})
            rows = [fixture(i) for i in range(24)]
            seed_all(42)
            result = learn.train(FakeHost(),rows,c,parent,time.monotonic())
            path = parent/"step-00003.pt"
            c.update(scale_fork=str(path),scale_fork_sha256=sf.digest(path))
            original = sf.digest(path)
            order = learn.stream(rows,c)*2

            def prepare(cfg,selected):
                state = torch.load(path,map_location="cpu",weights_only=False)
                return state,order,dict(panel="scale_replay_2304",origin=dict(weights=result["model_hash"]),identity={})

            stack.enter_context(patch.object(sf,"prepare",prepare))
            def run(name,config):
                out = root/"runs"/name
                out.mkdir()
                seed_all(13)
                host = FakeHost()
                info = sf.train(host,rows,config,out,time.monotonic())
                info.update(items=len(rows),cache_hits=host.hits,cache_writes=0,wall_s=10,peak_bytes=0)
                return out,info

            full,info = run("full",c)
            self.assertTrue(info["replay_verified"] and info["complete"])
            self.assertEqual((info["initial_step"],info["step"],info["suffix_events"]),(3,6,24))
            saved = sf.st.read(full/"fork_delta.json")["saved"]
            self.assertEqual([v["step"] for v in saved],[5,6])
            self.assertTrue(all(v["norm"] > 0 and v["candidate"] for v in saved))
            partial = dict(c,soft_limit=1)
            before,info = run("partial",partial)
            self.assertEqual(info["step"],4)
            self.assertFalse(sf.st.read(before/"fork_delta.json")["saved"][0]["candidate"])
            put(before,"config.json",partial)
            put(before,"request.json",dict(config_sha256=sf.digest(before/"config.json")))
            put(before,"exit.json",dict(rc=75,status="incomplete",seconds=11))
            put(before,"result.json",info)
            resume = before/"step-00004.pt"
            event = dict(saved=resume.name,model=info["model_hash"],sha256=sf.digest(resume))
            (before/"stdout.log").write_text(json.dumps(event)+"\n")
            cfg = dict(c,parents=["parent","partial"],resume=str(resume),resume_sha256=sf.digest(resume))
            after,done = run("after",cfg)
            self.assertTrue(done["complete"])
            def final(d):
                return torch.load(d/"step-00006.pt",map_location="cpu",weights_only=False)
            self.assertTrue(sf.st.identical(final(full),final(after)))
            self.assertEqual(sf.digest(path),original)
            # A mock receipt and miniature prefix isolate audit from the run registry.
            put(after,"config.json",cfg)
            put(after,"exit.json",dict(rc=0,status="passed",seconds=11))
            put(after,"result.json",done)
            src = root/"lt"
            src.mkdir()
            modules = ["scale_fork.py","schedule_train.py","continuation.py"]
            for name in modules:
                (src/name).touch()
            put(root,"sha256.json",{"lt/"+name:sf.digest(src/name) for name in modules})

            def receipt(d,config,complete):
                files = {p.name:dict(sha256=sf.digest(p)) for p in d.iterdir()}
                log = [json.dumps(dict(saved=r["file"],model=r["model"],sha256=r["sha256"]))
                       for r in sf.st.read(d/"fork_delta.json")["saved"]]
                return dict(run=d.name,files={}),files,log

            stack.enter_context(patch.object(sf,"precheck",return_value=(parent,c,None)))
            stack.enter_context(patch.object(sf,"manifest",return_value=rows))
            stack.enter_context(patch.object(sf.fit,"receipt",receipt))
            stack.enter_context(patch.object(sf.sl,"training",return_value=rows))
            stack.enter_context(patch.dict(sf.fit.PARAMS,m512=done["trainable"]))
            summary,evidence,history,book,own = sf.audit(after)
            self.assertEqual([v["step"] for v in history],list(range(1,7)))
            self.assertEqual((summary["measured_changes"],summary["steps"],summary["full_steps"]),(3,3,6))
            self.assertEqual((summary["events"],evidence["full_exposure"]["events"]),(24,48))
            self.assertEqual(book.summary()["visual_inputs"],own.summary()["visual_inputs"])
            self.assertEqual(set(evidence["checkpoints"]),{4,5,6})
            with self.assertRaisesRegex(ValueError,"resume lock"):
                run("bad",dict(cfg,resume_sha256="0"*64))
            with self.assertRaisesRegex(ValueError,"candidate drift"):
                sf.exposure(full,rows,order,3,6,list(range(1,10)))
            with patch.object(sf,"replay_inputs",return_value=dict.fromkeys(map(str,range(24)),"bad")):
                with self.assertRaisesRegex(ValueError,"historical routed input drift"):
                    run("drift",c)


if __name__ == "__main__":
    unittest.main()
