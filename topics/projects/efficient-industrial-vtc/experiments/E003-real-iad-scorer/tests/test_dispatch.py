"""Keep single-card update jobs independent and commit decisions only for complete triples."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import dispatch as d
from test_blocks import example


class ParallelExtensions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.before = d.blocks.decision(20, example(20, (.021, 0, 0)), "code")
        self.protocol = {"train": "a", "design": "b", "code_sha256": "code"}

    def test_same_decision_and_all_heads_overlap(self):
        sync = threading.Barrier(3, timeout=10)
        rows = example(30, (0, .006, 0))
        devices = {}
        def fake(home, protocol, previous, head, gpu):
            devices[head] = gpu
            sync.wait()
            return rows[head]
        with patch.object(d, "fit", side_effect=fake):
            actual = d.group(self.home, self.protocol, self.before, [4, 5, 6])
        self.assertEqual(devices, dict(zip(d.blocks.HEADS, (4, 5, 6))))
        self.assertEqual(actual, d.blocks.decision(30, rows, "code"))

    def test_failure_or_device_conflict_never_commits(self):
        rows = example(30, (0, .009, 0))
        def fake(home, protocol, previous, head, gpu):
            if head == "local":
                raise RuntimeError("GPU occupied")
            return rows[head]
        with patch.object(d, "fit", side_effect=fake), patch.object(d.blocks, "decision") as decide:
            with self.assertRaises(ValueError):
                d.group(self.home, self.protocol, self.before, [4, 4, 6])
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                d.group(self.home, self.protocol, self.before, [4, 5, 6])
            decide.assert_not_called()

    def test_certified_stop_only_repairs_final(self):
        (self.home/"formal").mkdir()
        terminal = dict(self.before, extend=False, next_epoch=None)
        with patch.object(d, "check_protocol", return_value=(self.protocol, terminal)), \
             patch.object(d, "group") as group:
            d.extend(self.home, 20, "saved", [4, 5, 6])
            group.assert_not_called()
        self.assertEqual(d.read_json(self.home/"formal/final.json"), terminal)

    def test_resume_only_on_matching_predecessor(self):
        prev = self.home / "formal/epoch-020/pointwise"
        prev.mkdir(parents=True)
        d.blocks.save(prev/"summary.json", {"v": 1})
        item = self.before["heads"]["pointwise"]
        item.update(directory=str(prev), summary_sha256=d.sha_file(prev/"summary.json"))
        with patch.object(d, "code_fingerprint", return_value="code"):
            out, cmd = d.args_for(self.home, self.protocol, self.before, "pointwise")
            self.assertNotIn("--resume", cmd)
            out.mkdir(parents=True)
            (out/"run.json").touch()
            self.assertEqual(d.args_for(self.home, self.protocol, self.before, "pointwise")[1],
                             cmd+["--resume"])
            item["summary_sha256"] = "a"*64
            with self.assertRaisesRegex(ValueError, "Predecessor"):
                d.args_for(self.home, self.protocol, self.before, "pointwise")

    def test_launcher_must_exit_cleanly_and_preserve_output(self):
        folder = self.home/"jobs/unit"
        out = self.home/"formal/epoch-030/global"
        for p in (folder, out):
            p.mkdir(parents=True)
        summary = {"outcome": "passed"}
        d.blocks.save(out/"summary.json", summary)
        d.blocks.save(folder/"request.json", dict(run_id="unit", stage="fit4096", cmd=["--out", str(out)]))
        (folder/"output.log").write_text(json.dumps(summary | {"summary_sha256": d.sha_file(out/"summary.json")})+"\n")
        for name in ("monitor.csv", "snapshot.json", "pip.freeze", "tracked.diff"):
            (folder/name).touch()
        evidence = {p.name:[p.stat().st_size, d.sha_file(p)] for p in folder.iterdir()}
        record = dict(run_id="unit", conflict=False, rc=0, files=evidence)
        for state in (None, record | {"conflict": True}, record | {"rc": -15}):
            if state:
                (folder/"exit.json").write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                d.verify_completion(self.home, out, summary)
        (folder/"exit.json").write_text(json.dumps(record))
        self.assertEqual(d.verify_completion(self.home, out, summary), "unit")
        (folder/"output.log").write_text("broken")
        with self.assertRaisesRegex(ValueError, "changed"):
            d.verify_completion(self.home, out, summary)
