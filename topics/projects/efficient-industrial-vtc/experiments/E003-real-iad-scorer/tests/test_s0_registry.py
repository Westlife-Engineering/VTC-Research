"""Exercise receipt validation and canonical registration without GPU data."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from s0_registry import EXPERIMENT, HEADS, ROOT, digest, export, scan, uri
from build_index import summaries

MODEL, DATASET = "1" * 40, "2" * 40
SOURCE, SPLIT, HOST = "3" * 64, "4" * 64, "5" * 64
SCHEDULE, FIT_CODE = "6" * 64, "7" * 64


def put(path, obj):
    payload = (json.dumps(obj, sort_keys=True) + "\n").encode()
    path.write_bytes(payload)
    return digest(payload)


def run_id(number):
    return f"20261220T1500{number:02d}Z-gpu41-{number:032x}"


class RegistryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name) / "real-s0"
        (self.home / "jobs").mkdir(parents=True)
        self.cache = self.home / "cache"
        self.staging = self.home.parent / "export"

    def job(self, number, stage, options, output, *, rc=0, conflict=False):
        job = self.home / "jobs" / run_id(number)
        code = job / "code" / EXPERIMENT
        (code / "s0").mkdir(parents=True)
        written = {
            "s0/geometry.py": f'MODEL_REVISION = "{MODEL}"',
            "s0/manifest.py": f'DATASET_REVISION = "{DATASET}"',
            "s0/extract4096.py": "# captured extractor",
            "s0/fit4096.py": "# captured optimizer",
            "s0/metrics4096.py": "# captured design evaluator",
            "supply.py": "# captured supplier",
        }
        snapshot = {}
        for name, text in written.items():
            data = (text + "\n").encode()
            (code / name).write_bytes(data)
            snapshot[(EXPERIMENT / name).as_posix()] = digest(data)
        (job / "tracked.diff").write_text("")
        (job / "monitor.csv").write_text("unix,temp\n")
        (job / "pip.freeze").write_text("torch==2.4.1\n")
        snapshot["assets.json"] = "8" * 64
        snapshot["pip.freeze"] = digest((job / "pip.freeze").read_bytes())
        put(job / "snapshot.json", snapshot)
        request = dict(run_id=job.name, git="9" * 40, cwd=str(ROOT / EXPERIMENT),
                       stage=stage, index=4, device="GPU-fixture",
                       cmd=["taskset", "-c", "64-71", "python", "-B", "-m",
                            stage if stage == "supply" else "s0." + stage,
                            "--cache", str(self.cache), *options],
                       source=digest(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()))
        put(job / "request.json", request)
        (job / "output.log").write_text(output if isinstance(output, str) else json.dumps(output))
        files = {}
        for path in job.iterdir():
            if path.is_file():
                payload = path.read_bytes()
                files[path.name] = [len(payload), digest(payload)]
        put(job / "exit.json", dict(run_id=job.name, rc=rc, conflict=conflict, peak_bytes=98,
                                     seconds=9, files=files))
        return job

    def smoke_cache(self):
        path = self.cache / "smoke" / "index.json"
        path.parent.mkdir(parents=True)
        sha = put(path, dict(metadata=dict(role="smoke", model=MODEL, dataset=DATASET,
                                          source_sha256=SOURCE, split_sha256=SPLIT, host_sha256=HOST,
                                          ids=["private-image"]), parts=[]))
        args = ["--source-sha256", SOURCE, "--split-sha256", SPLIT]
        receipt = dict(role="smoke", sha256=sha, host_sha256=HOST, restored=0)
        self.job(1, "extract4096", [*args, "--role", "smoke"], receipt)
        return sha

    def fit_plan(self, folder, head, train, design=None):
        folder.mkdir(parents=True)
        train_pins = dict(sha256=train, host_sha256=HOST, source_sha256=SOURCE, split_sha256=SPLIT)
        plan = dict(head=head, model_revision=MODEL, dataset_revision=DATASET, parent=None,
                    train=train_pins, design=train_pins | {"sha256": design} if design else None,
                    training_census={"views": 4096 if design else 128}, parameters=200,
                    start_step=0, final_step=5120 if design else 80, schedule_sha256=SCHEDULE,
                    code_sha256=FIT_CODE, recipe={"design_views": 512})
        return put(folder / "run.json", plan)

    def test_completed_gpu_receipts_and_registry_projection(self):
        smoke = self.smoke_cache()
        root = self.home / "smoke-pointwise"
        fit = self.fit_plan(root, "pointwise", smoke)
        args = ["--kind", "pointwise", "--out", str(root), "--smoke", "--train-sha256", smoke]
        paused = dict(outcome="paused", run_sha256=fit, state_sha256="a" * 64, step=37)
        self.job(2, "fit4096", [*args, "--stop-at", "37"], paused)
        receipt = dict(outcome="passed", run_sha256=fit, state_sha256="b" * 64,
                       final_step=80, schedule_sha256=SCHEDULE, epochs=[],
                       first_loss=.9, last_loss=.2, max_preclip_gradient_norm=5.)
        sha = put(root / "summary.json", receipt)
        self.job(3, "fit4096", [*args, "--resume"], receipt | {"summary_sha256": sha})
        broken = ["--source-sha256", SOURCE, "--split-sha256", SPLIT,
                  "--role", "train", "--smoke-sha256", smoke]
        self.job(4, "extract4096", broken, f"chunk 48 18.8 {'a' * 64} 52", rc=-15, conflict=True)
        pending = self.home / "jobs" / run_id(5)
        pending.mkdir()
        (pending / "exit.json").write_text('{"run_id":')

        self.assertEqual(export(self.home, self.staging), (4, 0, 1))
        runs = self.staging / "results" / "runs"
        records = [json.loads(path.read_text()) for path in sorted(runs.glob("*.json"))]
        self.assertEqual([item["status"] for item in records], ["passed", "incomplete", "passed", "failed"])
        self.assertEqual(records[2]["parent_run_ids"], [run_id(1), run_id(2)])
        self.assertTrue(records[3]["acceptance"]["device_conflict"])
        self.assertEqual(records[2]["acceptance"]["execution_milestone"], "smoke-passed")
        staged = summaries(ROOT, self.staging, "E003", {})
        self.assertIn("last_step,80", staged[self.staging / "results" / "metrics.csv"])
        with (self.staging / "results/s0-registry/jobs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[3]["last_cache_prefix_rows"], "48")
        self.assertNotIn("private-image", json.dumps(records) + json.dumps(rows))
        with patch("s0_registry.run_records", return_value=[(None, records[0])]):
            followup = self.staging.with_name("followup")
            self.assertEqual(export(self.home, followup), (3, 1, 1))
            self.assertFalse((followup / "results/runs" / f"{run_id(1)}.json").exists())

    def test_decision_requires_three_matching_completed_head_receipts(self):
        formal = self.home / "formal"
        train, design = "c" * 64, "d" * 64
        heads = {}
        losses = [0.4 - index / 100 for index in range(20)]
        for number, head in enumerate(HEADS, 1):
            folder = formal / "epoch-020" / head
            fit = self.fit_plan(folder, head, train, design)
            epoch_losses = [dict(epoch=i, train_loss=loss) for i, loss in enumerate(losses, 1)]
            logits = "e" * 64
            retention = dict(macro_defect_cell_recall=.95)
            metrics = dict(selection_score=.95, cell=dict(auroc=.9, average_precision=.8),
                           retention={"72": retention, "192": retention})
            validations = [row | {"validation": dict(metrics=metrics, logits_sha256=logits),
                                  "model": {"sha256": "f" * 64, "file": "fixture.pt"}}
                           for row in epoch_losses]
            receipt = dict(outcome="passed", run_sha256=fit, state_sha256="a" * 64,
                           final_step=5120, schedule_sha256=SCHEDULE, first_loss=.9, last_loss=.2,
                           max_preclip_gradient_norm=4., best=1, last=20, epochs=validations,
                           train_epochs=epoch_losses, replayed_epochs={"20": logits})
            sha = put(folder / "summary.json", receipt)
            args = ["--kind", head, "--out", str(folder), "--train-sha256", train, "--design-sha256", design]
            self.job(number, "fit4096", args, receipt | {"summary_sha256": sha})
            before = math.fsum(losses[-10:-5]) / 5
            after = math.fsum(losses[-5:]) / 5
            heads[head] = dict(directory=str(folder), run_sha256=fit, summary_sha256=sha, before=before,
                               after=after, relative_drop=(before - after) / before, trigger=True)
        decision = put(formal / "decision-020.json", dict(epoch=20, heads=heads, schedule_sha256=SCHEDULE,
                       source_sha256=FIT_CODE, relative_threshold=.005, extend=True, next_epoch=30))
        controls = self.home / "controls"
        controls.mkdir()
        put(controls / "through-20.json", dict(schema="real-iad-s0-control-triggers-v1", through_epoch=20,
            decisions={"20": decision}, still_training=True, expanded=False, reduced_lr=False,
            heads={head: dict(expanded=False, reduced_lr=False) for head in HEADS}))

        self.assertEqual(export(self.home, self.staging), (3, 0, 0))
        with (self.staging / "results/s0-registry/decisions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["arm"] for row in rows], list(HEADS))
        self.assertEqual(rows[0]["decision_sha256"], decision)
        self.assertEqual(rows[0]["reduced_lr_trigger"], "False")
        self.assertEqual(rows[0]["decision_uri"], uri(formal / "decision-020.json"))
        (self.home / "jobs" / run_id(3) / "exit.json").unlink()
        partial = self.staging.with_name("partial")
        self.assertEqual(export(self.home, partial), (2, 0, 1))
        self.assertEqual(len((partial / "results/s0-registry/decisions.csv").read_text().splitlines()), 1)

    def test_modified_launch_and_product_evidence_is_rejected(self):
        self.smoke_cache()
        index = self.cache / "smoke" / "index.json"
        payload = index.read_bytes()
        index.write_bytes(payload + b" ")
        with self.assertRaisesRegex(ValueError, "index.json: SHA-256"):
            export(self.home, self.staging)
        self.assertFalse(self.staging.exists())
        index.write_bytes(payload)
        (self.home / "jobs" / run_id(1) / "output.log").write_text("modified")
        with self.assertRaisesRegex(ValueError, "output.log: exit digest mismatch"):
            scan(self.home)


if __name__ == "__main__":
    unittest.main()
