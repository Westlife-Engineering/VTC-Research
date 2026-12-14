"""CPU fixtures exercise shard publication and checks without importing the GPU engine."""

import gzip
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import worker
import evaluate
import protocol
import preflight


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeEngine:
    model = NS(config=NS(image_token_id=1))
    drift = False

    def prepare(self, s, image, arm):
        v = torch.ones(576, 3584, dtype=torch.bfloat16)
        p = NS(input_ids=torch.ones((1, 576)), visual_tokens=v, input_embeds=v[None])
        return p, dict(grid=[[1, 48, 48]], visual_hash="hash"), None

    def prefill(self, s, p, arm, trace):
        ids = list(range(arm.k))
        info = dict(selected=ids, selection_order=ids, position_hash="pos")
        if arm.mode in ("AN", "DY", "ST"):
            info["anomaly"] = [0., float(s["gold"])] + [0.] * 574
        if arm.mode == "DY" and s["split"] == "cal":
            info["diversity_before_pick"] = {str(k): [1.] * 576 for k in (0, 32, 64, 191)}
        return arm.mode, info

    def decode(self, mode, s, trace):
        score = float(self.drift and mode == "DY")
        return dict(s=score, yes=score, no=0., generated_ids=[2753], raw="No")


class TestWorker(unittest.TestCase):
    def test_snapshot_keys_use_canonical_module_paths(self):
        from contextlib import redirect_stdout
        import io
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            cwd = Path(tmp).resolve()
            root = cwd / ".tmp/e005"
            snap = root / "code/snapshot"
            (snap / "shared").mkdir(parents=True)
            alias = snap / ".." / "snapshot"
            fake = dict(models={"7B": {"files": {}}}, s2prune=dict(files={}, revision="rev",
                        patch={"bytes": 0, "sha256": "stub"}),
                        inputs={"7B-texts.json": {"bytes": 0, "sha256": "stub"}})
            (cwd / "lock").write_text(json.dumps(fake))
            (cwd / "s2.diff").touch()
            (root / "inputs").mkdir()
            (root / "inputs/7B-texts.json").touch()
            def fixture_hash(path):
                return {"engine.py": "e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b",
                        "backend-protocol.json": "1380993af70bb7a4287ca1bdf94d737dbe9d014cea2c0bc54f9b70a65830e698"
                        }.get(path.name, "stub")
            for name in ("routing.py", "specs.py", "scoring.py", "engine.py"):
                (snap / "shared" / name).touch()
            with (patch.dict(os.environ, SRC=tmp, E005_HISTORY=str(cwd), SNAP=str(alias),
                             R=str(root), DATA=tmp),
                  patch.object(Path, "cwd", return_value=cwd),
                  patch.object(preflight, "LOCK", cwd / "lock"),
                  patch.object(preflight, "LOCK_SHA", "stub"),
                  patch.object(preflight, "DATASETS", ()),
                  patch.object(preflight, "hashfile", fixture_hash),
                  patch.object(preflight.subprocess, "check_output", return_value="rev")):
                preflight.main()
            audit = json.loads((snap / "preflight.json").read_bytes())
            self.assertIn(str((alias / "shared/engine.py").resolve()), audit["files"])

    def test_cpu_pipeline(self):
        import sys
        from contextlib import redirect_stdout
        import io
        ref = dict(id="ref", split="dev", official="train", source="KSDD2", category="surface",
                   group_id="ref", gold=0, prompt=worker.PROMPT, sha256="h")
        def jobs(dataset, phase, part=0, parts=1):
            rows = [dict(ref, id=phase+"-normal", group_id=phase+"-normal", split=phase)]
            if phase != "cal":
                rows.append(dict(rows[0], id=phase+"-pos", group_id=phase+"-pos", gold=1,
                                 micro=True, target=[[1], [1.]], components=[dict(grid=[[1],[1.]])]))
            return {"surface": [ref]}, rows
        base = NS(cpu=lambda x: x, tensor_hash=lambda x: "hash", pixels=lambda s: None, __file__=__file__)
        specs = NS(Arm=lambda **kw: NS(n=576, **kw), spec=lambda x: None,
                   REV={"7B":"fixture"}, digest=digest)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp) / ".tmp/e005"
            root.mkdir(parents=True)
            with (patch.dict(os.environ, R=str(root), CUDA_VISIBLE_DEVICES=""),
                  patch.object(worker, "jobs", jobs), patch.object(evaluate, "jobs", jobs),
                  patch.object(protocol, "jobs", jobs),
                  patch.object(worker, "checked_engine", return_value=(FakeEngine(), base, specs)),
                  patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                  patch.object(torch.cuda, "max_memory_reserved", return_value=0)):
                for phase in ("dev", "cal", "test"):
                    folder = root / phase
                    out = root / (phase+".json")
                    args = NS(dataset="KSDD2", phase=phase, part=0, parts=1,
                              freeze=root/"dev.json" if phase!="dev" else None,
                              cuts=root/"cal.json" if phase=="test" else None,
                              out=folder/"part.jsonl.gz")
                    worker.run(args)
                    cmd = ["evaluate.py","--phase",phase,"--dataset","KSDD2",
                           "--folder",str(folder),"--out",str(out)]
                    if args.freeze:
                        cmd.extend(["--freeze",str(args.freeze)])
                    if args.cuts:
                        cmd.extend(["--cuts",str(args.cuts)])
                    with patch.object(sys, "argv", cmd):
                        evaluate.main()
                report = json.loads(out.read_bytes())
                self.assertEqual(report["metrics"]["DY"]["auroc"], .5)
                self.assertEqual(report["metrics"]["DY"]["micro_recall"], 0.)
                self.assertEqual(report["calibration_sha256"], digest(root/"cal.json"))
                cal = json.loads((root/"cal.json").read_bytes())
                self.assertEqual(cal["normal_scale"]["surface"]["after_191_q50"]["n"], 1)
                self.assertNotIn("A_max", json.loads((root/"dev.json").read_bytes())["auroc"])
                self.assertEqual(cal["cuts"]["surface"]["A_max"]["value"], 0.)
                self.assertEqual(report["metrics"]["A_max"]["micro_recall"], 1.)
                self.assertEqual(report["diagnostics"]["A_max"]["micro_token_auroc"], [1., 1])
                self.assertEqual(report["diagnostics"]["DY"]["micro_top32_area"], [1., 1])
                self.assertEqual(set(report["fpr_gate"]), {"V", "ST"})

    def test_receipt_exclusion_and_interruption(self):
        ref = dict(id="ref", split="dev", official="train", source="KSDD2", category="surface",
                   group_id="ref", gold=0, prompt=worker.PROMPT, sha256="h")
        query = dict(ref, id="query", group_id="query", gold=1)
        engine = FakeEngine()
        base = NS(cpu=lambda x: x, tensor_hash=lambda x: "hash", pixels=lambda s: None,
                  __file__=__file__)
        specs = NS(Arm=lambda **kw: NS(n=576, **kw), spec=lambda x: None,
                   REV={"7B": "fixture"}, digest=digest)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / ".tmp/e005"
            root.mkdir(parents=True)
            args = NS(dataset="KSDD2", phase="smoke", part=0, parts=1, freeze=None,
                      out=root / "valid.jsonl.gz")
            with (patch.dict(os.environ, R=str(root), CUDA_VISIBLE_DEVICES=""),
                  patch.object(worker, "jobs", return_value=({"surface": [ref]}, [query])),
                  patch.object(worker, "identity", return_value="fixture"),
                  patch.object(worker, "checked_engine", return_value=(engine, base, specs)),
                  patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                  patch.object(torch.cuda, "max_memory_reserved", return_value=0)):
                worker.run(args)
                receipt = json.loads(Path(str(args.out) + ".done.json").read_bytes())
                self.assertEqual(receipt["sha256"], digest(args.out))
                self.assertEqual(receipt["banks"]["surface"]["references"][0]["id"], "ref")
                with gzip.open(args.out, "rt") as fp:
                    rows = list(map(json.loads, fp))
                self.assertEqual([r["arm"] for r in rows], list(worker.arms("smoke")))
                self.assertEqual(receipt["count"], len(rows))
                with self.assertRaisesRegex(ValueError, "fresh attempt"):
                    worker.run(args)
                engine.drift = True
                args.out = root / "failed.jsonl.gz"
                with self.assertRaisesRegex(ValueError, "lambda=0 diverged"):
                    worker.run(args)
                self.assertFalse(args.out.exists())
                self.assertFalse(Path(str(args.out) + ".done.json").exists())
                self.assertTrue(Path(str(args.out) + ".partial").exists())


if __name__ == "__main__":
    unittest.main()
