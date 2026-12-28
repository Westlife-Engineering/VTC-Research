"""CPU-only A8 acceptance. Optional read-only check of A2/A6 train evidence."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lt import continuation, learn, schedule_train as st
from lt.data import load_rows
from lt.worker import optimizer, put, seed_all


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = "m512"
        self.down = nn.Linear(3, 2)
        self.up = nn.Linear(2, 3)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, z):
        return z + self.up(self.down(z).tanh())


class FakeHost:
    writes = 0
    device = "cpu"
    model = nn.Identity().eval()

    def images(self, row, slots, must_hit):
        assert must_hit
        return row["group_id"]

    def pack(self, slots, q, m):
        return m(slots[-1]["z"]), None, [0, 1, 2]

    def logits(self, packed):
        return torch.cat([p[0] for p in packed])


def fake_inputs(i, *args):
    return [dict(idx=torch.tensor([0]), sources=[[0]], meta={}, z=torch.tensor([[i/12., 1., .3]]))]*2


def simulated_config(schedule):
    return dict(action="train", schedule=schedule, warmup_steps=2 if schedule.startswith("warm") else 0,
                tail_steps=2 if schedule.startswith("tail") else 0, lr=1e-4, arch="m512",
                slots=[0], routes=["global"], fields=["vis", "type", "loc"], k=1, ref_k=[1],
                objects_per_step=2, soft_limit=1580, save_steps=[2], source_hash="sim")


class ScheduleTest(unittest.TestCase):
    def test_rates(self):
        for kind in ("constant", "warm_constant", "warm_cosine", "tail_cosine"):
            c = simulated_config(kind)
            c.update(warmup_steps=16 if kind.startswith("warm") else 0,
                     tail_steps=96 if kind.startswith("tail") else 0)
            r = st.rates(c, 384)
            self.assertEqual(len(r), 384)
            if kind.startswith("warm"):
                self.assertEqual((r[0], r[15]), (1e-4/16, 1e-4))
            if kind == "tail_cosine":
                self.assertEqual(r[:288], [1e-4]*288)
                self.assertEqual(r[335], 5e-5)
            if kind.endswith("cosine"):
                self.assertEqual(r[-1], 0)
                self.assertTrue(all(a>b for a,b in zip(r[-96:], r[-95:])))
            else:
                self.assertEqual(r[15:], [1e-4]*369)
        with self.assertRaises(AssertionError):
            st.rates(dict(simulated_config("constant"), tail_steps=96), 384)
        self.assertFalse(st.identical(torch.tensor(0.), torch.tensor(-0.)))
        self.assertFalse(st.identical(float("nan"), 0.))

    def test_training(self):
        # Same reductions as learn.train, including per-object CE and gradient accumulation.
        rows = [dict(group_id=i, view_id=str(i), role="train", support_role="train",
                     support_view_ids=["s"], questions={f:dict(question_id=f+str(i), letters="ABC",
                     target=i%3) for f in ["vis","type","loc"]}) for i in range(12)]
        host = FakeHost()
        with contextlib.ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=st.ROOT/"scores"))
            root = Path(tmp)
            for module in (st, continuation):
                stack.enter_context(patch.object(module, "ROOT", root))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(learn, "inputs", fake_inputs))
            stack.enter_context(patch.object(learn, "frozen_init", lambda c,h: Tiny()))
            for name, value in (("get_rng_state", torch.zeros(16,dtype=torch.uint8)),
                                ("set_rng_state", None), ("synchronize", None), ("max_memory_allocated", 0)):
                stack.enter_context(patch.object(torch.cuda, name, return_value=value))
            parent = root/"runs"/"control"
            parent.mkdir(parents=True)
            c = simulated_config("constant")
            seed_all(42)
            learn.train(host, rows, c, parent, time.monotonic())
            evidence = {p.name:dict(sha256=st.digest(p)) for p in parent.iterdir()}
            stack.enter_context(patch.object(st, "original", return_value=(parent, evidence)))

            def run(label, cfg):
                out = root/"runs"/label
                out.mkdir()
                seed_all(42)
                result = st.train(host, rows, cfg, out, time.monotonic())
                return out, result

            _, result = run("replay", c)
            self.assertTrue(result["replay_exact"])
            for kind in ("tail_cosine", "warm_constant", "warm_cosine"):
                cfg = simulated_config(kind)
                full, output = run("full"+kind, cfg)
                logs = [json.loads(line) for line in (full/"updates.jsonl").read_bytes().splitlines()]
                self.assertEqual([r["lr"] for r in logs], st.rates(cfg,6))
                self.assertEqual(logs[-1]["update_norm"] == 0, kind.endswith("cosine"))
                partial = dict(cfg, soft_limit=1)
                before, info = run("before"+kind, partial)
                self.assertEqual(info["step"],1)
                put(before,"config.json",partial)
                put(before,"request.json",dict(config_sha256=st.digest(before/"config.json")))
                put(before,"exit.json",dict(rc=75,status="incomplete"))
                put(before,"result.json",info)
                path = before/"step-00001.pt"
                saved = dict(saved=path.name, model=info["model_hash"],sha256=st.digest(path))
                (before/"stdout.log").write_text(json.dumps(saved)+"\n")
                resume = dict(cfg, parents=[before.name], resume=str(path), resume_sha256=st.digest(path))
                after, result = run("after"+kind,resume)
                self.assertTrue(result["complete"])
                def final(out):
                    return torch.load(out/"step-00006.pt",map_location="cpu",weights_only=False)
                self.assertTrue(st.identical(final(full),final(after)))
                with self.assertRaises(AssertionError):
                    run("bad"+kind,dict(resume,resume_sha256="0"*64))
            # Replay the final 96 of 384 updates from a saved constant parent.
            rows = [dict(rows[i%12], group_id=i, view_id=str(i)) for i in range(384)]
            cfg = dict(c, objects_per_step=1, save_steps=[288])
            parent = root/"runs"/"long"
            parent.mkdir()
            seed_all(42)
            learn.train(host, rows, cfg, parent, time.monotonic())
            evidence = {p.name:dict(sha256=st.digest(p)) for p in parent.iterdir()}
            st.original.return_value = parent,evidence
            cfg.update(schedule_fork=str(parent/"step-00288.pt"),
                       schedule_fork_sha256=evidence["step-00288.pt"]["sha256"])
            for kind in ("constant","tail_cosine"):
                out, result = run("fork"+kind,dict(cfg, schedule=kind, tail_steps=96 if kind!="constant" else 0))
                self.assertEqual(result["initial_step"],288)
                self.assertIs(result["replay_exact"],True if kind=="constant" else None)
                self.assertGreater(st.read(out/"fork_delta.json")["norm"],0)
            for name,item in evidence.items():
                self.assertEqual(st.digest(parent/name),item["sha256"])

    @unittest.skipUnless(os.environ.get("A8_CHECK_ORIGINAL")=="1", "requires historical train snapshots")
    def test_original_cpu(self):
        for arch,(name,_) in st.ORIGINAL.items():
            parent = st.ROOT/"runs"/name
            c = dict(st.read(parent/"config.json"), parents=[name], require_cache=True, epochs=1,
                     schedule="tail_cosine", tail_steps=96, schedule_fork=str(parent/"step-00288.pt"),
                     schedule_fork_sha256=st.digest(parent/"step-00288.pt"))
            rows = load_rows(next(iter(c["manifests"])))
            order = learn.stream(rows,c)
            _,e = st.original(c, order)
            configs = Path(__file__).resolve().parents[1]/"configs"
            for arm in ("fork", "warm"):
                spec = st.read(configs/f"a8-{arm}.json")
                for job in spec["jobs"]:
                    if job["arch"] == arch:
                        resolved = {**st.read(parent/"config.json"), **spec["common"], **job}
                        st.original(resolved, order)
                        self.assertEqual(len(st.rates(resolved,384)),384)
            seed_all(42)
            m = learn.Adapter(arch)
            opt,sched = optimizer(m,c["lr"])
            for i in (0,288,384):
                s = st.checkpoint(parent,e,i)
                if i:
                    m.load_state_dict(s["weights"])
                    opt.load_state_dict(s["opt"])
                    sched.load_state_dict(s["scheduler"])
                self.assertTrue(st.identical(m.state_dict(),s["weights"]))
                self.assertTrue(st.identical(opt.state_dict(),s["opt"]))
                self.assertTrue(st.identical(sched.state_dict(),s["scheduler"]))
                self.assertEqual(s["gpu"].numel(),16)
            with self.assertRaises(AssertionError):
                st.original(dict(c,schedule_fork_sha256="0"*64),order)


if __name__ == "__main__":
    unittest.main()
