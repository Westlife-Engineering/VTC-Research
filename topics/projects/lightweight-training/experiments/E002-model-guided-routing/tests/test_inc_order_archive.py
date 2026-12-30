"""Synthetic queue, worker invocation and archive checks. No model or dataset involved."""
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from e002 import inc_order_check as check
from e002.config import EXP, digest


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return digest(path)


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.source = root / "parent"
        run = root / "run"
        shard = run / "work/test/q16-00"
        pair_file = shard / "pairs.json"
        pair_sha = save(pair_file, ["id"])
        job = dict(run=str(shard), name="q16-00", data_sha256="manifest", pairs_sha256=pair_sha, n=1,
                   cmd=["e002.inc_order", "--source", str(self.source), "--pairs", str(pair_file), "--selector", "q16"])
        self.snapshot = run / "provenance/test/source.json"
        self.snapshot.parent.mkdir(parents=True)
        tarpath = self.snapshot.with_name("source.tar.gz")
        files = {}
        with tarfile.open(tarpath, "w:gz") as tar:
            for name in ("PLAN.md", "pilot.json", "e002/inc_routes.py", "e002/inc_order.py"):
                data = name.encode()
                files[name] = hashlib.sha256(data).hexdigest()
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, BytesIO(data))
        self.index = dict(head="head", files=files, tar_sha256=digest(tarpath))
        self.queue_path = run / "config/test.queue.json"
        self.queue = dict(stage="test", jobs=[job], run=str(run), plan=files["PLAN.md"],
                          source_hash=save(self.snapshot, self.index))
        save(self.queue_path, self.queue)
        save(run / "provenance/initial.json", dict(run=str(run), parent=str(self.source), experiment_id="E002",
                                                   head="head", plan_sha256=files["PLAN.md"]))
        logs = shard / "logs"
        self.latest = logs / "latest.json"
        self.argv = ["bash", "-c", 'source "$1/env.sh"; shift; exec "$E002_PY" -B -u -m "$@"',
                     "inc", str(EXP), *job["cmd"]]
        self.attempt = dict(attempt="attempt", log=str(logs/"attempt.log"), passed=True, stage="test",
                            name="q16-00", code=0, start=1., end=5., pid=1, argv=self.argv)
        save(self.latest, self.attempt)
        save(logs/"attempt.json", self.attempt)
        event = dict(pid=1, epoch=3., name="inc-order", fingerprint="fp", counts={"pairs": 1})
        (logs / "timing.jsonl").write_text(json.dumps(dict(event, event="start")) + "\n" +
            json.dumps(dict(event, event="end", status="passed", notes={"answers_sha": "answers", "expected": 10})))
        self.expected = dict(selector="q16", kinds=["binary"], source=str(self.source), pilot=files["pilot.json"],
                             pair_file=str(pair_file), manifest="manifest", pairs_sha=pair_sha,
                             sources=dict(inc_routes="changed", inc_order=files["e002/inc_order.py"]))
        self.args = [shard, self.expected, 1, 10, "fp", "answers"]

    def verify(self):
        return check.archived_shard(check.archived_wave(self.snapshot, self.source), *self.args)

    def test_specific_archived_route(self):
        expected, evidence = self.verify()
        self.assertEqual(evidence["current_source_differences"], ["inc_routes"])
        self.assertEqual(expected["sources"]["inc_routes"], self.index["files"]["e002/inc_routes.py"])
        self.expected["sources"]["inc_order"] = "other"
        with self.assertRaisesRegex(ValueError, "outside archived routing"):
            self.verify()

    def test_tampered_archive_member_digest_even_after_queue_update(self):
        self.index["files"]["e002/inc_routes.py"] = "forged"
        self.queue["source_hash"] = save(self.snapshot, self.index)
        save(self.queue_path, self.queue)
        with self.assertRaisesRegex(ValueError, "archive member digest"):
            self.verify()

    def test_actual_argv_must_match_queue(self):
        self.attempt["argv"][-1] = "q24"
        save(self.latest, self.attempt)
        save(self.latest.with_name("attempt.json"), self.attempt)
        with self.assertRaisesRegex(ValueError, "actual argv"):
            self.verify()

    def test_wrong_shard_ids_or_data(self):
        for key, value in (("pairs_sha256", "bad"), ("data_sha256", "different"), ("n", 2)):
            bad = deepcopy(self.queue)
            bad["jobs"][0][key] = value
            save(self.queue_path, bad)
            with self.assertRaisesRegex(ValueError, "IDs, count or data"):
                self.verify()

    def test_answers_must_match_timing_ledger(self):
        self.args[-1] = "changed"
        with self.assertRaisesRegex(ValueError, "answer digest"):
            self.verify()
