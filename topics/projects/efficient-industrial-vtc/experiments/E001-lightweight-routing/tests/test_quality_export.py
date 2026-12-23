import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from real_eval import quality_export as exporter


PRIVATE = "private-question-or-run-id"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class QualityExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "score source"
        self.source.mkdir()
        self.lock = self.root / "source-lock.json"
        self.output = self.root / "publication"
        self.files = []
        self.config = dict(cohort="design", edge=672, arm="full", projection="last")
        self.main_slice = dict(self.config, kind="binary", slice="all", rule="generated")
        self.move = dict(n=4, pieces=4, clusters=4, categories=2, before=2, after=3, wrong_to_right=1,
                         right_to_wrong=0, both_right=2, both_wrong=1, net=1, retained=1, delta_pp=25,
                         lo_pp=0, hi_pp=50, bootstrap_draws=2000)

    def table(self, name, rows, *, file=None):
        filename = file or f"{name}.csv"
        fields = list(dict.fromkeys(
            [*exporter.REQUIRED_COLUMNS[name].split(), *(key for row in rows for key in row)]
        ))
        with (self.source / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        self.files.append(filename)

    def manifest(self):
        score = dict(schema=exporter.SCORE_SCHEMA, cohort_sha256="a" * 64, calibration_sha256="b" * 64,
                     scorer_sha256="c" * 64, aggregate_code_sha256="d" * 64, threshold=-.5, noise_band=.1,
                     joint_status="missing-structure-ground-truth", bootstrap_draws=2000, bootstrap_seed=42,
                     cohort_outputs="Quick is nested in design", source_runs=[dict(run_id=PRIVATE)],
                     tables=self.files)
        (self.source / "provenance.json").write_text(json.dumps(score), encoding="utf-8")

    def coverage(self, *, bank_status="missing"):
        rows = [dict(self.config, variant="original", status="complete", n=12, expected=12)]
        for arm in sorted(exporter.BANK_ARMS):
            for projection in ("last", "all"):
                observed = 12 if bank_status == "complete" else int(bank_status == "partial")
                rows.append(dict(self.config, arm=arm, projection=projection, variant="original",
                                 status=bank_status, n=observed, expected=12))
        self.table("coverage", rows)
        self.table("manual-missing", [dict(cohort="design", kind="joint-defect-structure", scored=0,
                                          status="missing-structure-ground-truth",
                                          reason="manual ground truth pending")])

    def test_export_retains_protocol_boundaries_and_source_integrity(self):
        self.coverage()
        full = dict(self.main_slice, expected=4, n=4, correct=2, invalid=1, accuracy=".5", n_min=576, n_max=576,
                    k_min=576, k_max=576, keep_min="1", keep_max="1", question_id=PRIVATE)
        shrink = dict(full, arm="resize-0.67", n_min=256, n_max=256, k_min=256, k_max=256)
        high = dict(full, cohort="quick", edge=1024, n_min=1369, n_max=1369, k_min=1369, k_max=1369)
        self.table("quality", [full, shrink, high, dict(full, rule="period", correct=3, invalid=0, accuracy=".75")])
        last = dict(self.main_slice, arm="div-3", ref="full", expected=4, ref_available=4, candidate_available=4,
                    **self.move)
        all_positions = dict(last, projection="all", after=2, wrong_to_right=0, both_wrong=2, net=0, delta_pp=0)
        self.table("paired", [last, all_positions, dict(last, arm="vs-3", expected=5)])
        binary = dict(self.main_slice, expected=4, n=4, positives=2, negatives=2, tp=1, fn=0, fp=1, tn=1,
                      invalid_positive=1, invalid_negative=0, tpr=".5", fpr=".5", tnr=".5", balanced_accuracy=".5")
        self.table("binary", [dict(binary, rule=rule) for rule in ("generated", "period", "common", "zero")])
        sliced = dict(self.main_slice, category="phone_battery", expected=4, n=4, correct=2, invalid=1, accuracy=".5")
        self.table("quality-by-category", [dict(sliced, slice="visible-tiny"), dict(sliced, cohort="quick")],
                   file="quality-by-category.001.csv")
        self.table("quality-by-category", [dict(sliced, rule="period"), dict(sliced, slice="normal")],
                   file="quality-by-category.002.csv")
        self.table("controls", [dict(self.main_slice, variant="swapped-image", expected=4,
                                     original_truth_correct=1, **self.move)])
        self.manifest()
        exporter.lock_scores(self.source, self.lock)
        exporter.export(self.lock, self.output)

        metadata = json.loads((self.output / "provenance.json").read_bytes())
        self.assertEqual(metadata["design_bank_coverage"]["status"], "missing")
        self.assertEqual(metadata["design_bank_coverage"]["expected_configurations"], 12)
        self.assertEqual(metadata["detail_cohort"], "design")
        self.assertEqual(metadata["joint_status"], "missing-structure-ground-truth")
        self.assertEqual(metadata["source_run_count"], 1)
        self.assertEqual(metadata["score_lock_sha256"], sha256(self.lock.read_bytes()).hexdigest())
        checked = metadata["source_files"]["quality-by-category.002.csv"]
        self.assertEqual(checked["sha256"], sha256((self.source / "quality-by-category.002.csv").read_bytes()).hexdigest())
        self.assertEqual(checked["uri"], f"ssh://gpu41{self.root}/score%20source/quality-by-category.002.csv")
        for entries in metadata["tables"].values():
            for entry in entries:
                raw = (self.output / entry["file"]).read_bytes()
                self.assertEqual(entry["sha256"], sha256(raw).hexdigest())
                self.assertEqual(entry["bytes"], len(raw))
                self.assertLessEqual(len(raw), exporter.MAX_BYTES)
                self.assertNotIn(PRIVATE.encode(), raw)
        self.assertNotIn(PRIVATE, (self.output / "provenance.json").read_text())
        budgets = {row["arm"] if row["edge"] == "672" else "high": row
                   for row in read_csv(self.output / "visual-budget.csv")}
        self.assertEqual(budgets["resize-0.67"]["processed_edge_px"], "448")
        self.assertEqual(budgets["resize-0.67"]["retained_of_grid"], "1")
        self.assertEqual(budgets["resize-0.67"]["retained_of_full"], "0.444444444")
        self.assertEqual(budgets["high"]["processed_edge_px"], "1036")
        self.assertEqual({r["slice"] for r in read_csv(self.output / "quality-by-category.csv")},
                         {"visible-tiny", "normal"})
        self.assertEqual({r["rule"] for r in read_csv(self.output / "binary.csv")},
                         {"generated", "period", "common", "zero"})
        self.assertEqual(read_csv(self.output / "manual-missing.csv")[0]["scored"], "0")
        moves = read_csv(self.output / "paired.csv")
        self.assertEqual(moves[0]["wrong_to_right"], "1")
        self.assertEqual(moves[0]["hi_pp"], "50")
        self.assertEqual(read_csv(self.output / "controls.csv")[0]["original_truth_correct"], "1")
        projection = read_csv(self.output / "projection-effects.csv")
        self.assertEqual(len(projection), 1)
        self.assertEqual(projection[0]["last_minus_all_pp"], "25")

    def test_same_size_change_in_private_table_aborts_without_publication(self):
        self.coverage()
        self.table("confusion", [dict(self.main_slice, truth="CH", guess="CH", n=3)])
        self.manifest()
        exporter.lock_scores(self.source, self.lock)
        table = self.source / "confusion.csv"
        raw = table.read_bytes()
        table.write_bytes(raw.replace(b",3,", b",4,").replace(b",3\r\n", b",4\r\n"))
        self.assertNotEqual(table.read_bytes(), raw)
        self.assertEqual(table.stat().st_size, len(raw))
        with self.assertRaisesRegex(ValueError, "Score SHA-256 or size differs.*confusion.csv"):
            exporter.export(self.lock, self.output)
        self.assertFalse(self.output.exists())

    def test_noncontiguous_shards_rejected(self):
        self.coverage()
        self.files.extend(["binary.001.csv", "binary.003.csv"])
        self.manifest()
        with self.assertRaisesRegex(ValueError, "Incomplete or mixed score CSV shards: binary"):
            exporter.lock_scores(self.source, self.lock)
        self.assertFalse(self.lock.exists())

    def test_bank_coverage_partial_and_complete(self):
        for i, status in enumerate(("partial", "complete")):
            with self.subTest(status=status):
                self.files.clear()
                self.coverage(bank_status=status)
                self.manifest()
                lock = self.root / f"source-lock-{i}.json"
                output = self.root / f"publication-{i}"
                exporter.lock_scores(self.source, lock)
                exporter.export(lock, output)
                metadata = json.loads((output / "provenance.json").read_bytes())
                bank = metadata["design_bank_coverage"]
                self.assertEqual(bank["status"], status)
                self.assertEqual(bank["observed_configurations"], 12)
                self.assertEqual(bank["complete_configurations"], 12 if status == "complete" else 0)

    def test_csv_sharding_accounts_for_utf8_and_repeats_header(self):
        rows = [dict(value="é" * 4) for _ in range(7)]
        with patch.object(exporter, "MAX_BYTES", 30):
            relative = exporter.csv_files(self.root, "table", rows, ["value"])
        self.assertEqual([r["file"] for r in relative], [f"table.{i:03d}.csv" for i in range(1, 5)])
        self.assertEqual([r["rows"] for r in relative], [2, 2, 2, 1])
        for part in relative:
            path = self.root / part["file"]
            self.assertEqual(path.stat().st_size, part["bytes"])
            self.assertEqual(len(read_csv(path)), part["rows"])
