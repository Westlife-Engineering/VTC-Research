"""Synthetic provenance and numerical replay tests for score-only records."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analysis_record as record


class AnalysisRecordTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="analysis-record-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.exp = self.root / "experiment"
        self.registered = self.exp / "results" / "runs"
        self.registered.mkdir(parents=True)

    def parent(self, split, job_updates=None):
        run_id = f"20270101T000000Z-gpu41-{split[-1] * 32}"
        run = self.root / "runs" / run_id
        attempt = run / "attempt-01"
        worker = attempt / "worker-0"
        worker.mkdir(parents=True)
        spec = dict(name="arm", k=16)
        job = dict(module="study", split=split, reorder=False, support_seed=42, batch=3, arms=[spec])
        job.update(job_updates or {})
        record.store(attempt / "source.json", {})
        source_sha = record.digest(attempt / "source.json")
        record.store(attempt / "config.json", dict(run_id=run_id, attempt=1, source_sha=source_sha,
                                                  e001="e001", model="model", data="data",
                                                  spec=dict(jobs=[job]), manifests={f"{split}.jsonl": "a" * 64}))
        config_sha = record.digest(attempt / "config.json")
        accepted = dict(accepted=True, rc=0)
        record.store(attempt / "dispatch.json", dict(passed=True, results=[accepted]))
        record.store(worker / "dispatch.json", accepted)
        for name in record.RAW:
            (worker / name).write_text(name)
        evidence = record.archive(attempt)
        parent = dict(kind="evaluation", status="passed", acceptance=dict(passed=True),
                      experiment_id="E003", run_id=run_id, artifact_uri=str(run),
                      attempts=[dict(index=1, status="passed", ended="closed", config=config_sha, source=source_sha)],
                      config_hash=config_sha, working_tree_hash=source_sha, evaluator_revision="e001",
                      model_revision="model", dataset_revision="data", evidence=[evidence], parent_run_ids=[])
        record.store(run / "run-record.json", parent)
        record.store(self.registered / f"{run_id}.json", parent)
        source = dict(path=str(worker), config=config_sha, arms=["arm"],
                      files={name: record.digest(worker / name) for name in record.RAW})
        return worker, source, job

    def test_closed_parent_and_receipt_evidence(self):
        worker, source, _ = self.parent("dev1")
        result = record.check_sources(self.root, [source], "dev1")
        self.assertEqual(len(result[0]), 1)
        source["files"].pop("pred.jsonl")
        with self.assertRaisesRegex(ValueError, "receipt source"):
            record.check_sources(self.root, [source], "dev1")
        source["files"]["pred.jsonl"] = record.digest(worker / "pred.jsonl")
        (worker / "pred.jsonl").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            record.check_sources(self.root, [source], "dev1")

    def test_unclosed_parent_and_missing_seal(self):
        worker, source, _ = self.parent("dev1")
        open_attempt = worker.parents[1] / "attempt-02"
        open_attempt.mkdir()
        with self.assertRaisesRegex(ValueError, "unclosed attempts"):
            record.check_sources(self.root, [source], "dev1")
        open_attempt.rmdir()
        seal = worker.parent / "evidence.json"
        seal.unlink()
        with self.assertRaises(FileNotFoundError):
            record.check_sources(self.root, [source], "dev1")

    def test_reject_unlocked_dev2_even_when_parent_registered(self):
        _, source, _ = self.parent("dev2")
        with patch.object(record, "HERE", self.exp):
            with self.assertRaisesRegex(ValueError, "lacks a frozen dev1 lock"):
                record.check_sources(self.root, [source], "dev2", require_registered=True)
        receipt = self.root / "receipt.json"
        record.store(receipt, dict(split="dev2"))
        with self.assertRaisesRegex(ValueError, "differs from explicit scope dev1"):
            record.receipt_inputs(receipt, "dev1")

    def test_dev2_thresholds_are_bound_to_registered_dev1_sources(self):
        worker, source, job = self.parent("dev1")
        parent_id = worker.parents[1].name
        lock = self.root / "dev1-lock.json"
        threshold = dict(value=0.25, operator=">", target_fpr=0.1)
        record.store(lock, dict(support_seed=42, reorder=False, batch=3, decision="synthetic",
                                arms=job["arms"], sources=[source], thresholds=dict(arm=threshold)))
        job.update(split="dev2", freeze=str(lock), freeze_hash=record.digest(lock))
        with patch.object(record, "HERE", self.exp):
            self.assertEqual(record.locked_thresholds(self.root, job, [parent_id])["thresholds"],
                             dict(arm=threshold))
            with self.assertRaisesRegex(ValueError, "lineage"):
                record.locked_thresholds(self.root, job, [])
            job["arms"] = [dict(name="arm", k=64)]
            with self.assertRaisesRegex(ValueError, "unfrozen dev2 arm"):
                record.locked_thresholds(self.root, job, [parent_id])
            (self.registered / f"{parent_id}.json").unlink()
            with self.assertRaisesRegex(ValueError, "unregistered"):
                record.locked_thresholds(self.root, job, [parent_id])

    def test_report_comparison_normalizes_serialization_and_preserves_counts(self):
        original, replay = self.root / "original", self.root / "replay"
        original.mkdir()
        replay.mkdir()
        outputs = {"arms.csv", "paired.json.gz"}
        for folder, stamp, threshold in ((original, 10, "0.10000000000000001"), (replay, 11, "0.1")):
            (folder / "arms.csv").write_text(f"arm,visible_joint,threshold\na,9,{threshold}\n")
            with gzip.GzipFile(folder / "paired.json.gz", "wb", mtime=stamp) as handle:
                handle.write(json.dumps(dict(metric=[9, 0.1])).encode())
        record.compare_report(original, replay, outputs)
        (replay / "arms.csv").write_text("arm,visible_joint,threshold\na,8,0.1\n")
        with self.assertRaisesRegex(ValueError, "visible_joint"):
            record.compare_report(original, replay, outputs)

    def test_receipt_rejects_method_drift(self):
        receipt = self.root / "receipt.json"
        record.store(receipt, dict(split="dev1", groups=None, controls=[], coverage=[], contrasts=[],
                                   outputs={name: "a" * 64 for name in record.REPORTS},
                                   analysis={name: "b" * 64 for name in record.METHODS}))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            record.receipt_inputs(receipt, "dev1")


if __name__ == "__main__":
    unittest.main()
