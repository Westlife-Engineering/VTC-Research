import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from real_eval import time_export as exporter


DESIGN = "1" * 64
PRIVATE = "/home/private/raw/answer-identity"


def save(path, record):
    data = json.dumps(record).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sample_group(scope="main", projection="last", arm="norm-3", suite="wall", fixed=8, partial=False):
    expected = sorted(exporter.slots(scope))
    accepted = expected[:1] if partial else expected
    pairs = [dict(shard=shard, direction=direction, gpu=["private-host", "private-device"],
                  full=PRIVATE + "/full", candidate=PRIVATE + "/candidate", gap_seconds=3.2)
             for shard, direction in accepted]
    values = dict(p50_speedup=1.25, p50_speedup_ci=[1.12, 1.5], p50_ratio=.8, p50_ratio_ci=[.7, .9],
                  p95_ratio=.9, p95_ratio_ci=[.82, 1.03], p50_diff_ms=-20, p50_diff_ci_ms=[-25, -15],
                  p95_diff_ms=-15, p95_diff_ci_ms=[-24, 4])

    def observed(ms, k, extra):
        segments = {} if suite == "wall" else dict(vision=dict(p50=25, p95=30), **extra)
        return dict(e2e=dict(p50=ms, p95=150), ttft=dict(p50=ms / 2, p95=60), p95_tail_objects=2,
                    min_ids=8, max_ids=8, output_ids=dict(p50=8, p95=8), peak_allocated=120,
                    peak_reserved=130, peak_transient=20, decode_ids_per_sec=70, decode_ms_per_id=14,
                    shapes=[dict(processor_px=[672, 672], n=576, k=k)], segments=segments)

    stats = dict(requests=16, unique_questions=8, objects=8, categories=4, repeats=2000,
                 full=observed(100, 576, {}), candidate=observed(80, 192, {"select": dict(p50=2, p95=3)}),
                 e2e=values, ttft=values)
    subsets = dict(both={"all": stats}, forward={"all": stats})
    if not partial:
        subsets["reverse"] = {"all": stats}
    return dict(scope=scope, edge=672, candidate=arm, projection=projection, suite=suite,
                fixed=fixed, complete=not partial, timing_schedules=[[[fixed, 0, 8]]],
                subsets=subsets, pairs=pairs, missing=sorted(set(expected) - set(accepted)))


def summary(groups=(), **fields):
    base = dict(schema=exporter.SCHEMA, design_sha256=DESIGN, provenance="local-measurement",
                frozen_calibration=None, resize_calibration=[], equal_time_retest=[], projection_audited=True,
                projection_consistency=[], prefix_headroom=[], issues=[], pair_groups=list(groups))
    return dict(base, **fields)


class TimeExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "publication"

    def source(self, name, record):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        digest = save(folder / "summary.json", record)
        return folder, digest

    def test_paired_statistics_coverage_and_privacy(self):
        last = sample_group(fixed=0)
        last["provisional_latency_checks"] = dict(p50_at_least_10pct=True, speedup_ci_above_one=True,
            p95_ci_within_5pct=True, p95_ci_state="within-tolerance", p50_ci_at_least_10pct=True)
        all_ = sample_group(projection="all", fixed=0)
        supported = dict(key=["main", 672, "norm-3", "wall", 0, 0, "forward", "candidate"],
                         last=PRIVATE, all=PRIVATE, requests=18, response_equal=17, same_card=True)
        rejected = dict(key=["main", 672, "norm-3", "wall", 0, 0, "reverse", "full"],
                        error="Different prompt answer " + PRIVATE)
        group = sample_group(suite="segments")
        partial = sample_group(arm="vs-3", partial=True)
        source, checksum = self.source("src", summary([last, all_, group, partial],
            projection_consistency=[supported], issues=[rejected]))
        exporter.export([source], self.output)
        main = self.output / "main"
        metadata = json.loads((main / "summary.json").read_text())
        self.assertEqual(metadata["formal_efficiency_claim"], "undetermined")
        self.assertEqual(metadata["sources"][0]["summary_sha256"], checksum)
        for folder in self.output.iterdir():
            for path in folder.iterdir():
                self.assertLess(path.stat().st_size, exporter.MAX_BYTES)
                self.assertNotIn(PRIVATE, path.read_text())
                self.assertNotIn("private-device", path.read_text())
        for entries in metadata["tables"].values():
            for entry in entries:
                self.assertEqual(entry["sha256"], sha256((main / entry["file"]).read_bytes()).hexdigest())
        self.assertTrue(any(row["p50_diff_ms"] == "-20" and row["p95_diff_ci_ms_hi"] == "4"
                            for row in read_csv(main / "timing-both.csv")))
        self.assertFalse(any(row["candidate"] == "vs-3" for row in read_csv(main / "timing-both.csv")))
        self.assertTrue(any(row["candidate"] == "vs-3" for row in read_csv(main / "timing-forward.csv")))
        self.assertTrue(any(row["segment"] == "select" and row["candidate_p50_ms"] == "2"
                            for row in read_csv(main / "segments.csv")))
        self.assertTrue(any(row["defect"] == "missing-projection-consistency-audit"
                            for row in read_csv(main / "defects.csv")))
        agreement, = read_csv(main / "projection-consistency.csv")
        self.assertEqual(agreement["response_equal"], "17")
        matched, = [row for row in read_csv(main / "projection-latency.csv") if row["status"] == "matched"]
        self.assertEqual(matched["all_minus_last_saving"], "0")
        receipt = read_csv(main / "pairs.csv")[0]
        self.assertEqual(len(receipt["pair_record_sha256"]), 64)
        self.assertEqual(json.loads((self.output / "quick" / "summary.json").read_text())["status"],
                         "no-accepted-comparisons")

    def test_frozen_calibration_and_unverified_main(self):
        match = dict(candidate="norm-3", edge=672, projection="last", chosen="resize-0.5", status="frozen",
                     available=list(exporter.RESIZES), target_ms=80, resize_ms=82, delta_ratio=.025,
                     curve=[dict(arm="resize-0.5", ms=82, grid=[dict(processor_px=[336, 336], n=144, k=144)])])
        cal = self.root / "cal"
        cal.mkdir()
        receipt = save(cal / "resize-calibration.json", dict(schema=exporter.SCHEMA, design_sha256=DESIGN,
                       matches=[match]))
        self.source("cal", summary([sample_group(scope="cal")], resize_calibration=[match],
                                    frozen_calibration=dict(sha256=receipt, path=PRIVATE)))
        retest = dict(candidate="norm-3", edge=672, projection="last", resize="resize-0.5", fixed=8,
                      status="equal-time", target_ms=80, resize_ms=82, delta_ratio=.025, same_shard_cards=True,
                      same_timing_schedule=True)
        main, _ = self.source("main", summary([sample_group()], equal_time_retest=[retest],
                                             frozen_calibration=dict(sha256=receipt, path=PRIVATE)))
        exporter.export([main], self.output, ("main",))
        row, = read_csv(self.output / "main" / "equal-time.csv")
        self.assertEqual(row["status"], "unverified-calibration-receipt")
        another = self.root / "verified"
        exporter.export([main, cal], another)
        row, missing = read_csv(another / "main" / "equal-time.csv")
        self.assertEqual((row["status"], row["delta_ms"]), ("equal-time", "2"))
        self.assertEqual(missing["status"], "missing-timescore-retest")
        curve, = read_csv(another / "cal" / "calibration-curve.csv")
        self.assertEqual(curve["shape"], "336x336:N=144:K=144")
        (cal / "resize-calibration.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            exporter.export([main, cal], self.root / "invalid")

    def test_equal_time_boundaries_and_wrong_status(self):
        for i, ms in enumerate((76, 84, 75.99, 84.01)):
            status = "equal-time" if 76 <= ms <= 84 else "different-time"
            record = dict(candidate="norm-3", edge=672, projection="last", resize="resize-0.5", fixed=8,
                          status=status, target_ms=80, resize_ms=ms, delta_ratio=ms / 80 - 1,
                          same_shard_cards=True, same_timing_schedule=True)
            for invalid in (False, True):
                if invalid:
                    record["status"] = "equal-time" if status == "different-time" else "different-time"
                stem = f"boundary{i}-{invalid}"
                src, _ = self.source(stem, summary([sample_group()], equal_time_retest=[record],
                                      frozen_calibration=dict(sha256="a" * 64, path=PRIVATE)))
                out = self.root / ("out-" + stem)
                if invalid:
                    with self.assertRaisesRegex(ValueError, "disagrees"):
                        exporter.export([src], out, ("main",))
                else:
                    exporter.export([src], out, ("main",))

    def test_overlapping_summaries_rejected_and_csv_split(self):
        group = sample_group()
        a, _ = self.source("first", summary([group]))
        b, _ = self.source("second", summary([group], projection_audited=False))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            exporter.export([a, b], self.output)
        self.assertFalse(self.output.exists())
        with patch.object(exporter, "MAX_BYTES", 40):
            receipts = exporter.csv_files(self.root, "table", [dict(value="123456789") for _ in range(7)])
        self.assertEqual([r["rows"] for r in receipts], [3, 3, 1])
        self.assertTrue(all(r["bytes"] < 40 for r in receipts))


if __name__ == "__main__":
    unittest.main()
