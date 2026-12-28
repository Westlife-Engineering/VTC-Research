"""Synthetic CPU tests for the DScale5 training and audit gates."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import torch

from lt import large_fork as lf
from lt.worker import put, seed_all
if __package__:
    from .test_scale_fork import FakeHost, Tiny, fake_inputs, fixture
else:
    from test_scale_fork import FakeHost, Tiny, fake_inputs, fixture

LOCKS = dict(large_fork="parent/step-00672.pt", large_fork_sha256="weights",
             large_evidence_sha256="evidence", large_register_sha256="registered")


class Gate(unittest.TestCase):
    def test_config(self):
        parent = Path("parent")
        with patch.object(lf, "registered_parent", return_value=(parent, LOCKS)), \
                patch.object(lf, "parent_audit"), patch.object(lf, "cache_parents", return_value=["camera", "normal"]):
            job = lf.job("t320", "newnormal")
            panel, = job["panels"]
            p = lf.ROOT/"manifests"/(panel+".jsonl")
            cfg = dict(job, start=0, stop=None, stride=1, side=448, taps=[16], slots=[0], ref_k=[16],
                       env_hash=lf.fit.ENV, model_revision=lf.fit.REVISION, dataset_revision=lf.fit.REAL,
                       precision="BF16 host / FP32 adapter", attention="sdpa", timeout_seconds=1740,
                       source_dir="fixture", source_hash="test", commit="test", manifests={str(p):lf.SUFFIX[panel]})
            with patch.object(lf, "digest", return_value=lf.SUFFIX[panel]):
                self.assertEqual(lf.precheck(cfg), parent)
                for change in (dict(lr=1e-5), dict(epochs=2), dict(slots=[1]), dict(soft_limit=1581),
                               dict(parents=["parent", "camera"]), dict(large_fork_sha256="other"),
                               dict(require_cache=False), dict(routes=["pool"]), dict(arch="m512"),
                               dict(init="other"), dict(save_steps=[1152]), dict(timeout_seconds=1750),
                               dict(large_register_sha256="other"), dict(manifests={})):
                    with self.subTest(**change), self.assertRaises(ValueError):
                        lf.precheck(dict(cfg, **change))

    def test_cache_layers(self):
        records = {}
        for kind in ("camera", "normals"):
            spec = json.loads((Path(__file__).resolve().parents[1]/"configs"/f"large-cache-{kind}.json").read_bytes())
            panel, = spec["common"]["panels"]
            lock = lf.NORMAL if kind == "normals" else lf.SUFFIX[panel]
            for fields in spec["jobs"]:
                label = fields["label"]
                d = lf.ROOT/"runs"/label
                records[d/"config.json"] = dict(**spec["common"], **fields, stop=None, slots=[0],
                    manifests={str(lf.ROOT/"manifests"/(panel+".jsonl")): lock},
                    model_revision=lf.fit.REVISION, dataset_revision=lf.fit.REAL, taps=[16], side=448)
                records[d/"exit.json"] = dict(status="passed", rc=0)
                records[d/"result.json"] = dict(complete=True, processed=480, items=480)
                records[lf.fit.REGISTER/(label+".json")] = dict(action="prepare", artifact_uri=str(d),
                                                               config_hash="test", status="passed")
        def lookup(names):
            return [lf.ROOT/"runs"/n for n in names]
        with patch.object(lf.fit, "registered", lookup), patch.object(lf.st, "read", records.__getitem__), \
                patch.object(lf, "digest", return_value="test"):
            self.assertEqual([len(lf.cache_parents(m)) for m in lf.ARMS], [0,8,10])
            records[d/"result.json"]["processed"] -= 1
            with self.assertRaisesRegex(ValueError, "processed"):
                lf.cache_parents("newnormal")

    def test_parent(self):
        summary = dict(label="DScale3-new-m512", panel=lf.PARENT, arch="m512", steps=288,
                       full_steps=672, events=2304, questions=6912, measured_changes=288, nonzero_lr=288)
        full = dict(events=5376, objects=5376, images=5376, semantic=16128, questions=16128,
                    qids=16128, route_views=5376, refs=120, ref_objects=24)
        evidence = dict(full_exposure=full, segments=[dict(run="parent", evidence="evidence", register="registered")],
                        checkpoints={672:dict(candidate=True, run="parent", file="weights")},
                        manifest=lf.sf.SUFFIX[lf.PARENT])
        book = Mock()
        book.summary.return_value = full
        with patch.object(lf.sf, "audit", return_value=(summary, evidence, [None]*672, book, None)):
            lf.parent_audit(Path("parent"), "m512", LOCKS)
            for record, change in [(summary, dict(label="DScale3-camera-m512")), (full, dict(objects=3072)),
                                   (summary, dict(full_steps=671)), (evidence["checkpoints"][672], dict(candidate=False)),
                                   (evidence["segments"][0], dict(register="changed"))]:
                with patch.dict(record, change), self.assertRaises(ValueError):
                    lf.parent_audit(Path("parent"), "m512", LOCKS)

    def test_missing_parent(self):
        with patch.object(lf.fit, "registered", side_effect=ValueError("missing registered labels")), \
                self.assertRaisesRegex(ValueError, "missing registered"):
            lf.job("m512", "replay")

    def test_realized_counts(self):
        for mode in lf.SUFFIX:
            books = (Mock(), Mock())
            for b in books:
                b.prefixes = {}
            for step in lf.SAVES:
                n = (step-672)*8
                objects = 5376 + (n//4 if "newnormal" in mode else 0)
                images = 5376 if "replay" in mode else step*8
                for book, count, groups, photos in ((books[0], step*8, objects, images), (books[1], n, n, n)):
                    book.prefixes[step] = dict(events=count, questions=count*3, objects=groups, images=photos,
                        rgb=photos, cameras=photos, pairs=photos, query_inputs=photos, visual_inputs=photos,
                        routed_inputs=photos, route_views=photos, qids=3*photos, semantic=3*photos,
                        query_tokens=count*192, ref_tokens=count*48, refs=120, ref_objects=24, ref_files=120,
                        routes=json.dumps({r+"@64":count//3 for r in lf.fit.ROUTES}, sort_keys=True))
                    book.summary.return_value = book.prefixes[step]
            lf.verify_exposure(mode, *books)
            books[0].prefixes[1056]["objects"] = 8448
            with self.assertRaisesRegex(ValueError, "objects"):
                lf.verify_exposure(mode, *books)


class TinyContinuation(unittest.TestCase):
    def test_split_train_and_audit(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=os.getenv("DSCALE5_TMP"))))
            for module in (lf, lf.continuation):
                stack.enter_context(patch.object(module, "ROOT", root))
            stack.enter_context(patch.multiple(lf, FORK=3, END=6, SAVES=[5,6]))
            stack.enter_context(patch.object(lf.learn, "frozen_init", lambda c,h:Tiny()))
            stack.enter_context(patch.object(lf.learn, "inputs", fake_inputs))
            for name, value in (("get_rng_state", torch.zeros(16, dtype=torch.uint8)),
                                ("set_rng_state", None), ("synchronize", None), ("max_memory_allocated", 0)):
                stack.enter_context(patch.object(torch.cuda, name, return_value=value))
            stack.enter_context(redirect_stdout(StringIO()))
            parent = root/"runs"/"parent"
            parent.mkdir(parents=True)
            c = dict(action="train", arch="m512", fields=list(lf.SINGLES), slots=[0], k=64, ref_k=[16],
                     routes=lf.fit.ROUTES, lr=1e-4, objects_per_step=8, soft_limit=1580,
                     save_steps=[5,6], source_hash="fixture", parents=["parent"], label="replay",
                     source_dir=str(root), panels=["large_replay_3840"], manifests={"replay":"fixture"})
            rows = [fixture(i) for i in range(24)]
            seed_all(42)
            result = lf.learn.train(FakeHost(), rows, c, parent, time.monotonic())
            p = parent/"step-00003.pt"
            c.update(large_fork=str(p), large_fork_sha256=lf.digest(p))
            order = lf.learn.stream(rows, c)*2

            def prepare(cfg, selected):
                state = torch.load(p, map_location="cpu", weights_only=False)
                origin = dict(weights=result["model_hash"], prefix=dict(parent=parent.name), segments=[],
                              token_ids=list(range(9)))
                fork = dict(panel=c["panels"][0], origin=origin, identity={})
                history, book = [], lf.sl.Exposure()
                lf.sl.process(parent, c, order, 0, 3, [lf.fit.LR]*6, history, book, None)
                return state, order, fork, history, book

            def receipt(d, config, complete):
                files = {p.name:dict(sha256=lf.digest(p)) for p in d.iterdir()}
                log = [json.dumps(dict(saved=r["file"], model=r["model"], sha256=r["sha256"]))
                       for r in lf.st.read(d/"fork_delta.json")["saved"]]
                return dict(run=d.name, files={}), files, log

            stack.enter_context(patch.object(lf, "prepare", prepare))
            stack.enter_context(patch.object(lf.fit, "receipt", receipt))
            stack.enter_context(patch.object(lf.sl, "training", return_value=rows))

            def run(name, config):
                d = root/"runs"/name
                d.mkdir()
                seed_all(13)
                host = FakeHost()
                r = lf.train(host, rows, config, d, time.monotonic())
                r.update(items=len(rows), cache_hits=host.hits, cache_writes=0, wall_s=10, peak_bytes=0)
                put(d, "config.json", config)
                put(d, "request.json", dict(config_sha256=lf.digest(d/"config.json")))
                put(d, "exit.json", dict(rc=0 if r["complete"] else 75,
                    status="passed" if r["complete"] else "incomplete", seconds=11))
                put(d, "result.json", r)
                event = lf.st.read(d/"fork_delta.json")["saved"][-1]
                (d/"stdout.log").write_text(json.dumps(dict(saved=event["file"], model=r["model_hash"],
                                                             sha256=event["sha256"]))+"\n")
                return d, r

            full, r = run("full", c)
            self.assertTrue(r["replay_verified"] and r["complete"])
            before, r = run("partial", dict(c, soft_limit=1))
            self.assertEqual(r["step"], 4)
            resume = before/"step-00004.pt"
            cfg = dict(c, parents=["parent","partial"], resume=str(resume), resume_sha256=lf.digest(resume))
            after, done = run("after", cfg)
            self.assertTrue(done["complete"])
            def final(d):
                return torch.load(d/"step-00006.pt", map_location="cpu", weights_only=False)
            self.assertTrue(lf.st.identical(final(full), final(after)))
            self.assertEqual(lf.digest(p), c["large_fork_sha256"])
            src = root/"lt"
            src.mkdir()
            modules = ["large_fork", "scale_fork", "schedule_train", "continuation",
                       "supervision_ledger", "fit_training"]
            for name in modules:
                (src/(name+".py")).touch()
            put(root, "sha256.json", {"lt/"+n+".py":lf.digest(src/(n+".py")) for n in modules})
            stack.enter_context(patch.object(lf, "precheck", return_value=parent))
            stack.enter_context(patch.object(lf.sf, "manifest", return_value=rows))
            stack.enter_context(patch.dict(lf.fit.PARAMS, m512=done["trainable"]))
            with patch.object(lf, "verify_exposure"):
                summary, evidence, history, book, own = lf.audit(after)
            self.assertEqual([v["step"] for v in history], list(range(1,7)))
            self.assertEqual((summary["events"], evidence["full_exposure"]["events"]), (24,48))
            self.assertEqual(book.summary()["visual_inputs"], own.summary()["visual_inputs"])
            self.assertEqual(set(evidence["checkpoints"]), {4,5,6})
            with self.assertRaisesRegex(ValueError, "resume lock"):
                run("bad", dict(cfg, resume_sha256="0"*64))
            with self.assertRaisesRegex(ValueError, "candidate drift"):
                lf.exposure(full, rows, order, 3, 6, list(range(1,10)))
            with patch.object(lf, "replay_inputs", return_value=dict.fromkeys(map(str,range(24)), "bad")):
                with self.assertRaisesRegex(ValueError, "historical routed input drift"):
                    run("drift", c)


if __name__ == "__main__":
    unittest.main()
