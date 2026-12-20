"""A partial timing file must never substitute for a completed pair."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from ivt import evidence, interruption, ledger, queue
from ivt.spec import BASELINE, digest, put, read


class Interrupted(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for mod in (evidence, interruption, ledger, queue):
            fix = patch.object(mod, "RUNS", self.base)
            fix.start()
            self.addCleanup(fix.stop)
        self.wave = self.base / "waves" / "batch"
        self.folder = self.base / "jobs" / "partial"
        spec = ["ablate","public-1","vs_fast-3","all","wall","0"]
        self.spec = spec
        put(self.wave/"requests.json", dict(name="soft", tasks={"tag":spec, "next":spec}, gpus=[2], prior={}))
        event = dict(tag="tag", phase="start", at=time.time()-12, gpu=2)
        (self.wave/"events.jsonl").write_text(json.dumps(event) + "\n")
        put(self.folder/"request.json", dict(run_id="partial", git="commit", start=time.time()-10,
            source=digest({}), tag="tag", index=2, model=BASELINE, mode=spec[0], args=spec[1:],
            disk_free=300000, parent=None))
        put(self.folder/"snapshot.json", {})
        (self.folder/"timing.jsonl.gz").write_bytes(b"incomplete")
        self.bound = datetime.now(timezone.utc).isoformat()

    def stop(self):
        interruption.record("batch", ["partial"], self.bound, 143)

    def test_no_fabricated_exit_and_retry_has_parent(self):
        with patch.object(evidence,"index",return_value={"tag":("soft",self.spec)}):
            with self.assertRaises(AssertionError):
                evidence.retry_request(("soft",),"premature")
            self.stop()
            ok, ledger_rows, gaps, _ = evidence.coverage(("soft",))
            self.assertFalse(ok)
            self.assertEqual(list(gaps),[("tag",0)])
            self.assertIsNone(ledger_rows[0]["rc"])
            retry = evidence.retry_request(("soft",),"again")
        self.assertEqual(retry, {"tag~again":self.spec})
        self.assertEqual(queue.lineage(retry)["tag~again"], {"0":["partial"]})
        self.assertEqual(queue.successful("soft"),{})
        items, waves, _ = ledger.scan()
        self.assertEqual(waves["batch"]["pending"], 1)
        self.assertEqual(waves["batch"]["interrupted"], 1)
        self.assertEqual(waves["batch"]["completed"], 0)
        self.assertIsNone(items[0]["rc"])
        self.assertTrue(items[0]["end_is_upper_bound"])
        self.assertEqual(items[0]["supervisor_rc"],143)
        self.assertFalse((self.folder/"exit.json").exists())
        self.assertFalse((self.wave/"result.json").exists())
        self.assertEqual(len((self.wave/"events.jsonl").read_text().splitlines()),1)
        with self.assertRaises(AssertionError):
            self.stop()

    def test_refuse_changed_evidence_or_conflicting_success(self):
        self.stop()
        log = self.wave/"events.jsonl"
        original = log.read_bytes()
        log.write_bytes(original + b" ")
        with self.assertRaises(AssertionError):
            interruption.wave_state(self.wave,read(self.wave/"requests.json"),[])
        log.write_bytes(original)
        (self.folder/"timing.jsonl.gz").write_bytes(b"edited")
        with self.assertRaises(AssertionError):
            ledger.scan()
        put(self.folder/"exit.json",dict(rc=0))
        with self.assertRaises(AssertionError):
            interruption.receipt(self.folder)

    def test_existing_result_prevents_reclassification(self):
        put(self.wave/"result.json", dict(complete={"tag":"partial"}))
        with self.assertRaises(AssertionError):
            self.stop()
        self.assertFalse((self.folder/"interrupted.json").exists())

    def test_receipt_must_cover_every_output(self):
        from ivt.spec import sha
        files = {p.name: [p.stat().st_size, sha(p)] for p in self.folder.iterdir()}
        record = dict(rc=0, files=files)
        ledger.verify_files(self.folder, record)
        with self.assertRaises(AssertionError):
            ledger.verify_files(self.folder, dict(rc=0, files={}))
        del files["timing.jsonl.gz"]
        with self.assertRaises(AssertionError):
            ledger.verify_files(self.folder, record)

    def test_no_idle_gpu_on_first_attempt(self):
        from ivt import records
        key = "zero_jobs"
        tasks = {"same": ["bisection", "public-0", "vs-8", "last", "wall", "0"]}
        commit = "7"*40
        folder = self.base/"waves"/key
        put(self.base/"matrix"/"one.json",tasks)
        put(folder/"requests.json", dict(name="one", gpus=[4], tasks=tasks, prior={}, queue_git=commit))
        put(folder/"result.json",dict(complete={}, failed={}, pending=[["same",None,0]]))
        (folder/"events.jsonl").write_text('{"phase":"unavailable"}\n')
        summary = dict(jobs=0,hashes={},prior=[],pending=1,failed=0,completed=0,requested=1,
                       releases=1,seconds=0,wall_seconds=0.1,disk_bytes=0)
        with patch.object(records, "RUNS", self.base):
            item = records.wave(self.base/"out",key,summary,[],{},{})
        self.assertEqual(item["status"],"incomplete")
        self.assertEqual(item["gpu_hours"],0)
        self.assertEqual(item["git_commit"],commit)
        self.assertEqual(item["parent_run_ids"],[])
        self.assertTrue(item["acceptance"]["no_inference"])
        self.assertNotIn("snapshot_uri",item)

    def test_startup_file_clock_can_precede_request(self):
        import os
        from datetime import timedelta
        stamp = (datetime.now(timezone.utc) - timedelta(seconds=11)).timestamp()
        for path in self.folder.iterdir():
            os.utime(path,(stamp,stamp))
        self.stop()
        job, = ledger.scan()[0]
        self.assertIsNone(job["rc"])
        self.assertTrue(job["end_is_upper_bound"])
        (self.folder/"unexpected.bin").write_bytes(b"later")
        with self.assertRaises(AssertionError):
            ledger.scan()
