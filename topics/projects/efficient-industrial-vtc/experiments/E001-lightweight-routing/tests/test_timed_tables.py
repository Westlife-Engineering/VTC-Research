"""Check evidence pinning, publication scope and frozen-resize comparisons."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import timed_tables as tables


LOCK = "a" * 64
SOURCE = "b" * 64
OTHER = "c" * 64


def write(path, raw):
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def timed_arm(questions, correct, p50):
    coverage = dict(expected_questions=142, timing_complete=questions == 142,
                    observed_questions=dict(forward=questions, reverse=questions),
                    quality_matched_questions=questions,
                    timing_schedules=[[[1, 240, 8], [8, 120, 8], [0, 200, 8]]])
    stats = dict(correct=correct, invalid=1, accuracy=correct / questions)
    subset = {"all": {"generated": {"candidate": stats, "paired": {"n": questions}}}}
    return dict(coverage=coverage, timescore_sha256=SOURCE,
                timed_quality={lane: subset for lane in tables.DIRECTIONS}, quality_run_same_questions=subset,
                latency={"both": {"all": {"candidate": {"e2e": {"p50": p50}}}}})


class TimedTablesTests(unittest.TestCase):
    def test_same_question_resize_only_when_whole_roster_is_proven(self):
        target, resize = timed_arm(142, 80, 100), timed_arm(142, 75, 95)
        rows = list(tables.resize_quality({}, target, resize))
        self.assertEqual([r["sample"] for r in rows], ["forward", "reverse", "independent"])
        self.assertEqual(rows[0]["n"], 142)
        self.assertAlmostEqual(rows[0]["target_minus_resize_pp"], 100 * 5 / 142)
        self.assertEqual(rows[0]["paired_transitions_status"], "unavailable-in-aggregate")

        for target, resize in ((target, timed_arm(140, 75, 95)),
                               (timed_arm(140, 80, 100), timed_arm(140, 75, 95))):
            rows = list(tables.resize_quality({}, target, resize))
            self.assertEqual({r["quality_status"] for r in rows}, {"partial-common-roster-unverified"})
            self.assertTrue(all("target_minus_resize_pp" not in r for r in rows))

    def test_equal_time_requires_same_lock_card_and_schedule(self):
        base = dict(resize="resize-0.8", lock_sha256=LOCK)
        target, resize = timed_arm(142, 80, 100), timed_arm(142, 75, 95)
        published = dict(base, status="equal-time", target_ms="100", resize_ms="95", same_shard_cards="True",
                         same_timing_schedule="True", calibration_receipt_verified="True")
        known = {SOURCE: LOCK}
        result = tables.resize_timing(base, target, resize, known, published, {SOURCE})
        self.assertEqual(result["timing_status"], "equal-time")
        self.assertEqual(result["resize_over_target"], .95)
        result = tables.resize_timing(base, target, resize, known, None, set())
        self.assertEqual(result["timing_status"], "same-card-receipt-unavailable")
        self.assertEqual(result["resize_p50_ms"], 95)
        result = tables.resize_timing(base, target, resize, {SOURCE: OTHER}, published, {SOURCE})
        self.assertEqual(result["timing_status"], "unverified-calibration-receipt")
        different_card = dict(published, status="cross-card-retest", same_shard_cards="False")
        result = tables.resize_timing(base, target, resize, known, different_card, {SOURCE})
        self.assertEqual(result["timing_status"], "cross-card-retest")
        self.assertFalse(result["same_shard_cards"])
        with self.assertRaisesRegex(ValueError, "medians disagree"):
            tables.resize_timing(base, target, resize, known, dict(published, target_ms="101"), {SOURCE})

    def test_missing_direction_and_unaudited_fields_stay_missing(self):
        audit = dict(questions=0, left_only=24, right_only=0, geometry_fields={})
        row = tables.agreement_row({}, "forward-vs-reverse", "both", "full", audit)
        self.assertEqual((row["questions"], row["left_only"], row["right_only"]), (0, 24, 0))
        self.assertIsNone(row["geometry_grid"])
        self.assertNotIn("generated_correctness_mismatch", row)

    def test_reject_tampering_and_do_not_publish_receipt_identifiers(self):
        with TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
            p = Path(scratch)
            coverage = dict(timing_complete=False, missing_slots=[[0, "forward"], [0, "reverse"]],
                            expected_questions=24)
            rows = [dict(candidate=arm, projection=projection, status="missing-timing", coverage=coverage)
                    for arm in (*tables.PREFIXES, "vs-3", "vs-8") for projection in tables.PROJECTIONS]
            payload = dict(schema=tables.TIMED_SCHEMA, source_type="local-measurement", scope="quick", edge=672,
                           formal_efficiency="undetermined", cohort_sha256=LOCK, analysis_sha256=OTHER,
                           timing_sources=[], timing_run_receipts=[{"run_id": "PRIVATE-RUN"}],
                           quality_source=dict(calibration_sha256=LOCK, provenance_sha256=OTHER, threshold=-.5,
                                               noise_band=0, run_lists_sha256=[SOURCE],
                                               source_runs=[dict(run_id="PRIVATE-PIECE")]), rows=rows)
            src = p / "timed-quality.json"
            digest = write(src, json.dumps(payload).encode())
            summary, records, _ = tables.load_timed(src, digest)
            coverage = tables.coverage_row(dict(scope="quick", candidate="prefix-3"), records["prefix-3", "all"])
            self.assertEqual(coverage["quality_gate"], "not-applicable-prefix")
            self.assertNotIn("PRIVATE", json.dumps(summary))
            src.write_bytes(src.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tables.load_timed(src, digest)

            payload["rows"][0]["timed_quality"] = {}
            digest = write(src, json.dumps(payload).encode())
            with self.assertRaisesRegex(ValueError, "Prefix can only"):
                tables.load_timed(src, digest)

    def test_file_partition_and_manifest(self):
        rows = defaultdict(list, table=[dict(a=str(i), b="x" * 15) for i in range(11)])
        with TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch, patch.object(tables, "MAX_BYTES", 50):
            root = Path(scratch)
            manifest = tables.render(rows, root, "table")
            self.assertGreater(len(manifest), 1)
            combined = []
            for part in manifest:
                raw = (root / part["file"]).read_bytes()
                observed = list(csv.DictReader(raw.decode().splitlines()))
                self.assertEqual((len(raw), len(observed), sha256(raw).hexdigest()),
                                 (part["bytes"], part["rows"], part["sha256"]))
                self.assertLess(len(raw), tables.MAX_BYTES)
                combined.extend(observed)
            self.assertEqual(combined, rows["table"])


if __name__ == "__main__":
    unittest.main()
