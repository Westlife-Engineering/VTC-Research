"""Exercise the validation replay and terminal receipt using CPU-only fixtures."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from s0_registry import (
    EXPERIMENT, HEADS, LAUNCH_FILES, REPLAY_SCHEMA, ROOT, VALIDATION_SCHEMA,
    Job, digest, export, launcher, uri, verify_run,
)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def put(path, obj):
    payload = encode(obj) + b"\n"
    path.write_bytes(payload)
    return digest(payload)


def run_id(number):
    return f"20261220T1500{number:02d}Z-gpu41-{number:032x}"


class ValidationRegistryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name) / "real-s0"
        self.formal = self.home / "formal"
        self.formal.mkdir(parents=True)
        self.staging = self.home.parent / "export"
        self.fits, self.controls = [], []
        self.selected = {}
        self.legacy = dict(epoch=140, extend=True, next_epoch=150)
        self.legacy_sha = put(self.formal / "decision-140.json", self.legacy)
        for number, head in enumerate(HEADS, 1):
            directory = self.formal / "epoch-020" / head
            directory.mkdir(parents=True)
            summary = directory / "summary.json"
            model_sha, logits_sha = digest(head.encode()), digest(bytes([number]))
            best = dict(epoch=20 - number, loss=.1 * number, directory=str(directory),
                        model_sha256=model_sha, logits_sha256=logits_sha)
            best["summary_sha256"] = put(summary, dict(epochs=[
                dict(epoch=best["epoch"], model=dict(file="model.pt", sha256=model_sha),
                     validation=dict(logits_file="logits.npz", logits_sha256=logits_sha)),
            ]))
            self.selected[head] = best
            fit = dict(run_id=run_id(number), stage="main-fit", status="passed", arm=head,
                       product_uri=uri(summary), product_sha256=best["summary_sha256"],
                       last_epoch=20, wall_seconds=1)
            self.fits.append(Job(dict(run_id=run_id(number)), fit, None, None, directory, {}, []))
            endpoint_dir = self.formal / "epoch-140" / head
            endpoint = dict(run_id=run_id(number + 3), stage="extension-fit", status="passed", arm=head,
                            product_uri=uri(endpoint_dir / "summary.json"), product_sha256="a" * 64,
                            last_epoch=140, wall_seconds=1)
            self.fits.append(Job(dict(run_id=run_id(number + 3)), endpoint, None, None,
                                 endpoint_dir, {}, []))
            self.controls.append(dict(epoch=140, extend=True, next_epoch=150, arm=head,
                                      run_id=run_id(number + 3), relative_drop=.012, trigger=True,
                                      decision_sha256=self.legacy_sha))
        self.replay = self.make_replay()
        self.final = dict(schema=VALIDATION_SCHEMA, epoch=140, extend=False, next_epoch=None,
                          legacy_sha256=self.legacy_sha, heads={
                              head: {"validation_best": best.copy()} for head, best in self.selected.items()},
                          replay=dict(job=self.replay.row["run_id"],
                                      exit_sha256=self.replay.record["evidence"][0]["sha256"]))
        self.valgate = ModuleType("valgate")
        self.valgate.verify_final = Mock()

    def make_replay(self, number=7, *, decision_sha=None, rc=0):
        decision_sha = decision_sha or self.legacy_sha
        job_id = run_id(number)
        folder = self.home / "jobs" / job_id
        code = folder / "code" / EXPERIMENT
        (code / "s0").mkdir(parents=True)
        sources = {
            "s0/geometry.py": 'MODEL_REVISION = "' + "1" * 40 + '"\n',
            "s0/manifest.py": 'DATASET_REVISION = "' + "2" * 40 + '"\n',
            "valgate.py": "# validation program\n",
        }
        snapshot = {}
        for name, contents in sources.items():
            payload = contents.encode()
            (code / name).write_bytes(payload)
            snapshot[(EXPERIMENT / name).as_posix()] = digest(payload)
        for name in ("tracked.diff", "monitor.csv", "pip.freeze"):
            (folder / name).write_bytes(b"")
        snapshot["pip.freeze"] = digest(b"")
        put(folder / "snapshot.json", snapshot)
        cmd = ["python", "-B", "-m", "valgate", "replay", "--end", "140",
               "--decision-sha256", decision_sha]
        put(folder / "request.json", dict(run_id=job_id, source=digest(encode(snapshot)),
            stage="validation", index=4, device="GPU-fixture", cwd=str(ROOT / EXPERIMENT),
            git="9" * 40, cmd=cmd))
        put(folder / "output.log", dict(schema=REPLAY_SCHEMA, epoch=140, legacy_sha256=self.legacy_sha,
                                        heads=self.selected, extra="allowed"))
        files = {}
        for name in LAUNCH_FILES:
            payload = (folder / name).read_bytes()
            files[name] = [len(payload), digest(payload)]
        receipt = dict(run_id=job_id, rc=rc, conflict=False, peak_bytes=5, seconds=1, files=files)
        put(folder / "exit.json", receipt)
        return launcher(self.home, folder, (folder / "exit.json").read_bytes())

    def run_export(self, jobs=None):
        with (patch("s0_registry.scan", return_value=(jobs or [*self.fits, self.replay], [])),
              patch("s0_registry.decisions", return_value=self.controls),
              patch("s0_registry.verify_run"),
              patch("s0_registry.run_records", return_value=()),
              patch.dict(sys.modules, {"valgate": self.valgate})):
            return export(self.home, self.staging)

    def test_final_exports_replay_and_model_provenance(self):
        final_sha = put(self.formal / "final.json", self.final)
        halt = self.home / "logs" / "validation-halt-140.json"
        halt.parent.mkdir()
        halt_sha = put(halt, dict(endpoint=140, event="pause-scheduling-only-for-val-loss-revision",
                                  job=run_id(6)))
        self.assertEqual(self.run_export(), (7, 0, 0))
        self.valgate.verify_final.assert_called_once_with(self.formal, self.final, self.legacy)
        ledger = self.staging / "results" / "s0-registry"
        final = json.loads((ledger / "final.json").read_text())
        self.assertEqual(final["source"]["sha256"], final_sha)
        self.assertEqual(final["controller_halt"]["sha256"], halt_sha)
        self.assertIs(final["extend"], False)
        self.assertIs(final["legacy_decision"]["extend"], True)
        self.assertEqual(final["legacy_decision"]["sha256"], self.legacy_sha)
        self.assertEqual(final["replay"]["run_id"], run_id(7))
        self.assertEqual(final["replay"]["output"]["sha256"], self.replay.row["log_sha256"])
        pointwise = final["heads"]["pointwise"]
        self.assertEqual((pointwise["epoch"], pointwise["fit_run_id"]), (19, run_id(1)))
        self.assertEqual(pointwise["model_uri"],
                         uri(self.formal / "epoch-020" / "pointwise" / "model.pt"))
        self.assertEqual(pointwise["logits_sha256"], self.selected["pointwise"]["logits_sha256"])
        run_path = ledger.parent / "runs" / f"{run_id(7)}.json"
        run = json.loads(run_path.read_text())
        verify_run(run_path, run, "E003", ROOT)
        self.assertEqual(run["kind"], "replay")
        self.assertEqual(run["parent_run_ids"], [run_id(4), run_id(5), run_id(6)])
        with (ledger / "decisions.csv").open() as source:
            self.assertEqual([row["next_epoch"] for row in csv.DictReader(source)], ["150"] * 3)
        self.assertIn("手动停止调度", (ledger / "README.md").read_text())

    def test_absent_final_keeps_legacy_decisions_and_registers_finished_replay(self):
        self.assertEqual(self.run_export(), (7, 0, 0))
        self.valgate.verify_final.assert_not_called()
        ledger = self.staging / "results" / "s0-registry"
        self.assertFalse((ledger / "final.json").exists())
        self.assertIn("控制器要求追加至第 150 轮", (ledger / "README.md").read_text())

    def test_final_rejects_bad_exit_or_changed_selection(self):
        bad_exit = self.final | {"replay": {"job": run_id(7), "exit_sha256": "a" * 64}}
        bad_heads = {"heads": self.final["heads"] | {"pointwise": {
            "validation_best": self.selected["pointwise"] | {"loss": .2}}}}
        for final, detail in ((bad_exit, "replay job"), (self.final | bad_heads, "checkpoint differs")):
            with self.subTest(detail=detail):
                put(self.formal / "final.json", final)
                with self.assertRaisesRegex(ValueError, detail):
                    self.run_export()
                self.assertFalse(self.staging.exists())

    def test_replay_rejects_mismatched_command_but_keeps_nonzero_exit(self):
        with self.assertRaisesRegex(ValueError, "replay receipt differs from launch"):
            self.make_replay(8, decision_sha="b" * 64)
        failed = self.make_replay(9, rc=1)
        self.assertEqual(failed.row["status"], "failed")
        self.assertIsNone(failed.validation_receipt)


if __name__ == "__main__":
    unittest.main()
