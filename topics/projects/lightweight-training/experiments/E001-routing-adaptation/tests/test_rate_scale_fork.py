"""DScale8. Synthetic CPU fork, restart and audit without image data or a run registry."""
from contextlib import ExitStack, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import continuation, learn, rate_scale_fork as rf, scale_fork as sf
from lt.worker import put, seed_all


def private(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = private("_dscale3_fixture", Path(__file__).with_name("test_scale_fork.py"))


class Protocol(unittest.TestCase):
    def test_roster_and_rejections(self):
        spec = rf.st.read(Path(rf.__file__).resolve().parents[1]/rf.SPEC)
        jobs = spec["jobs"]
        self.assertEqual(len(jobs), 8)
        self.assertEqual({(j["arch"], *j["panels"]) for j in jobs},
                         {(a, p) for a in rf.ARCHES for p in rf.SUFFIX})
        weights = {j["arch"]: j["rate_scale_fork_sha256"] for j in jobs}
        with patch.object(rf, "selected", return_value=weights):
            self.assertEqual(spec, rf.specification())
        old = dict(commit="cpu", source_dir="cpu", source_hash="hash", soft_limit=1580,
                   timeout_seconds=1740, slots=[0], ref_k=[16])
        job = jobs[0]
        panel, = job["panels"]
        path = rf.ROOT/"manifests"/(panel+".jsonl")
        c = {**old, **spec["common"], **job, "manifests": {str(path): rf.SUFFIX[panel]}}
        parent = Path(job["rate_scale_fork"]).parent
        with patch.object(rf, "specification", return_value=spec), \
                patch.object(rf, "locked_parent", return_value=(parent, old, {})), \
                patch.object(rf, "digest", return_value=rf.SUFFIX[panel]):
            rf.precheck(c)
            rf.precheck(rf._Config(c))
            for change in [dict(lr=1e-4), dict(epochs=2), dict(k=16), dict(slots=[1]),
                           dict(require_cache=False), dict(save_steps=[672]), dict(soft_limit=1600),
                           dict(parents=[parent.name]), dict(rate_scale_fork_sha256="0"*64),
                           dict(manifests={}), dict(panels=["scale_camera_2304"]), dict(panels=[]),
                           dict(init=c["rate_scale_fork"]), dict(scale_fork=c["rate_scale_fork"]),
                           dict(schedule="constant"), dict(label="DScale8-replay-m128")]:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    rf.precheck(dict(c, **change))

    def test_private_rates(self):
        fast, base = rf._engine("m512"), rf._engine("m1536")
        self.assertEqual((fast.fit.LR, base.fit.LR, sf.fit.LR), (2e-4, 1e-4, 1e-4))
        self.assertIsNot(fast.fit, base.fit)
        self.assertIsNot(fast.precheck, sf.precheck)
        self.assertEqual(set(sf.st.ORIGINAL), {"m512", "t320"})
        c = rf._Config(rate_scale_fork="parent", rate_scale_fork_sha256="sha")
        self.assertEqual(c["scale_fork"], "parent")
        self.assertEqual(c["scale_fork_sha256"], "sha")
        self.assertEqual(continuation.protocol(c), json.loads(json.dumps(c)))
        self.assertNotIn("scale_fork", c)


class CPUFork(unittest.TestCase):
    def test_new_and_replay(self):
        for arch, arm in (("m512", "replay"), ("m1536", "new")):
            with self.subTest(arch=arch, arm=arm), ExitStack() as stack:
                self.exercise(arch, arm, stack)

    def exercise(self, arch, arm, stack):
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=rf.ROOT/"tmp")))
        stack.enter_context(redirect_stdout(StringIO()))
        engine = rf._engine(arch)
        stack.enter_context(patch.object(rf, "_engine", return_value=engine))
        stack.enter_context(patch.object(continuation, "ROOT", root))
        for module in (engine, rf):
            stack.enter_context(patch.multiple(module, ROOT=root, FORK=3, END=6, SAVES=[5, 6]))
        for name, value in (("get_rng_state", torch.zeros(16, dtype=torch.uint8)),
                            ("set_rng_state", None), ("synchronize", None), ("max_memory_allocated", 0)):
            stack.enter_context(patch.object(torch.cuda, name, return_value=value))

        def tiny(config, host):
            model = fixture.Tiny()
            model.name = config["arch"]
            return model

        engine.learn = private("lt._tiny_learn", learn.__file__)
        engine.learn.frozen_init = tiny
        engine.learn.inputs = fixture.fake_inputs
        parent = root/"runs"/"parent"
        parent.mkdir(parents=True)
        panel = f"scale_{arm}_2304"
        c = dict(action="train", arch=arch, fields=list(sf.SINGLES), slots=[0], k=64, ref_k=[16],
                 routes=sf.fit.ROUTES, lr=rf.RATES[arch], objects_per_step=8, soft_limit=1580,
                 save_steps=[5, 6], source_hash="fixture", parents=["parent"],
                 source_dir=str(Path(rf.__file__).resolve().parents[1]), label=f"DScale8-{arm}-{arch}",
                 panels=[panel], manifests={arm:"fixture"})
        prefix = [fixture.fixture(i) for i in range(24)]
        rows = prefix if arm == "replay" else [fixture.fixture(i) for i in range(24, 48)]
        seed_all(42)
        result = engine.learn.train(fixture.FakeHost(), prefix, c, parent, time.monotonic())
        path = parent/"step-00003.pt"
        c.update(rate_scale_fork=str(path), rate_scale_fork_sha256=sf.digest(path))
        order = learn.stream(prefix, c) + learn.stream(rows, c)

        def prepare(cfg, selected):
            state = torch.load(path, map_location="cpu", weights_only=False)
            return state, order, dict(panel=panel, origin=dict(weights=result["model_hash"]),
                                      identity=dict(shared_objects=24 if arm=="replay" else 0))

        engine.prepare = prepare

        def run(name, config):
            out = root/"runs"/name
            out.mkdir()
            seed_all(13)
            host = fixture.FakeHost()
            info = rf.train(host, rows, config, out, time.monotonic())
            info.update(items=len(rows), cache_hits=host.hits, cache_writes=0, wall_s=10, peak_bytes=0)
            put(out, "config.json", config)
            put(out, "request.json", dict(config_sha256=sf.digest(out/"config.json")))
            put(out, "result.json", info)
            put(out, "exit.json", dict(seconds=11, rc=0 if info["complete"] else 75,
                                       status="passed" if info["complete"] else "incomplete"))
            events = [json.dumps(dict(saved=x["file"], model=x["model"], sha256=x["sha256"]))
                      for x in sf.st.read(out/"fork_delta.json")["saved"]]
            (out/"stdout.log").write_text("\n".join(events)+"\n")
            return out, info

        full, info = run("full", c)
        self.assertEqual(info["replay_verified"], arm == "replay")
        self.assertEqual(sf.st.read(full/"fork.json")["lr"], rf.RATES[arch])
        before, short = run("partial", dict(c, soft_limit=1))
        self.assertFalse(short["complete"])
        self.assertFalse(sf.st.read(before/"fork_delta.json")["saved"][0]["candidate"])
        point = before/"step-00004.pt"
        cfg = dict(c, parents=["parent", "partial"], resume=str(point), resume_sha256=sf.digest(point))
        after, done = run("after", cfg)
        self.assertTrue(done["complete"])
        snapshots = [torch.load(d/"step-00006.pt", map_location="cpu", weights_only=False)
                     for d in (full, after)]
        self.assertTrue(sf.st.identical(*snapshots))
        self.assertEqual(sf.digest(path), c["rate_scale_fork_sha256"])
        self.assertNotIn("scale_fork", sf.st.read(after/"config.json"))
        with self.assertRaisesRegex(ValueError, "resume lock"):
            run("bad", dict(cfg, resume_sha256="0"*64))
        with self.assertRaisesRegex(ValueError, "candidate drift"):
            engine.exposure(full, rows, order, 3, 6, list(range(1, 10)))

        def receipt(d, config, complete):
            files = {v.name: dict(sha256=sf.digest(v)) for v in d.iterdir()}
            return dict(run=d.name, files={}), files, (d/"stdout.log").read_text().splitlines()

        # Keep both real audit paths. Substitute the tiny prefix, registry and source index only.
        engine.fit = SimpleNamespace(**dict(vars(engine.fit), receipt=receipt, PARAMS={arch:done["trainable"]}))
        engine.precheck = lambda cfg: (parent, c, None)
        engine.manifest = lambda *args: rows
        src = Path(c["source_dir"])
        names = ["lt/"+m+".py" for m in ("rate_scale_fork", "scale_fork", "rate_training", "fit_training",
                 "supervision_ledger", "schedule_train", "continuation")] + [rf.SPEC, rf.BASE_SPEC]
        index = {name: sf.digest(src/name) for name in names}
        original = sf.st.read

        def read(p):
            return index if p == src/"sha256.json" else original(p)

        with patch.object(engine.sl, "training", return_value=prefix), patch.object(sf.st, "read", read):
            summary, evidence, history, book, own = rf.audit(after)
        self.assertEqual([u["lr"] for u in history], [rf.RATES[arch]]*6)
        self.assertEqual((summary["measured_changes"], summary["steps"], summary["full_steps"]), (3, 3, 6))
        self.assertEqual((summary["events"], evidence["full_exposure"]["questions"]), (24, 144))
        self.assertEqual(book.summary()["objects"], 24 if arm == "replay" else 48)
        self.assertEqual(set(evidence["checkpoints"]), {4, 5, 6})
        book.prefixes[5]["semantic"] -= 1
        with self.assertRaisesRegex(ValueError, "semantic"):
            rf.coverage(summary, evidence, history, book, own)


if __name__ == "__main__":
    unittest.main()
