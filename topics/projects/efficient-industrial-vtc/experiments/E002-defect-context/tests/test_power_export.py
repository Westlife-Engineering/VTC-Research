"""Exercise the aggregate-only export with successful synthetic E002 receipts."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics.editplan import DESIGN_SHA256
from diagnostics.power import analyze
from diagnostics.power_export import MAX_BYTES, _csv, export
from test_effects import _item


FINGERPRINT = "a" * 64
VIEW_MARKER = "private-view-name-never-export"


def write_json(path, data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def current_sha(path):
    return sha256(path.read_bytes()).hexdigest()


class PowerExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.source = cls.root / "power"
        items = [_item(index, role, both=False, dose_varies=(index == 0))
                 for role in ("normal", "visible") for index in range(4)]
        for item in items:
            plan = item["plan"]
            plan.update(cohort_sha256=DESIGN_SHA256, design_pair_count=96,
                        code_sha256=dict.fromkeys(("editplan.py", "geometry.py", "operators.py"), FINGERPRINT))
            plan["case"]["revision"] = "b" * 40
        summary = analyze(iter(items), 1., .125, cls.source)
        # Unknown keys with private detail must never be copied to the publication.
        source_table = cls.source / "scenarios.json"
        data = json.loads(source_table.read_bytes())
        data["private"] = [VIEW_MARKER]
        table_sha = write_json(source_table, data)
        summary["files"]["scenarios.json"] = dict(bytes=source_table.stat().st_size, sha256=table_sha)
        summary_sha = write_json(cls.source / "summary.json", summary)
        comparisons = {arm: dict(n=16, **dict.fromkeys(
            ("first_hash_changed", "first_id_changed", "generated_ids_changed", "option_logits_changed",
             "raw_response_changed"), 0)) for arm in ("full", "uniform-3", "uniform-8")}
        jobs = [dict(run_id=VIEW_MARKER, git="b" * 40, images=8,
                     counts=dict(initial=16, repeats=9, uncached=3, questions=16),
                     **dict.fromkeys(("protocol", "launcher_sha256", "source", "summary"), FINGERPRINT))]
        cls.evidence = dict(cohort=DESIGN_SHA256, effects=None, analysis="power", scope="quick", selectors=["uniform"],
                            images=8, summary_sha256=summary_sha, comparisons=comparisons, jobs=jobs,
                            **dict.fromkeys(("runs_sha256", "wrapper", "calibration"), FINGERPRINT))
        cls.evidence_sha = write_json(cls.source / "evidence.json", cls.evidence)

    def rows(self, directory, name):
        with (directory / f"{name}.csv").open(newline="") as handle:
            return list(csv.DictReader(handle))

    def test_paired_power_export_preserves_quotas_and_exact_scopes(self):
        directory = self.root / self._testMethodName
        manifest = export(self.source, self.evidence_sha, directory)
        self.assertEqual(manifest["questions"], 16)
        self.assertEqual(manifest["effects_provenance"], "local-measurement")
        self.assertEqual(manifest["scenario_provenance"], "estimate")
        self.assertEqual(manifest["planning"]["candidate_objects_per_class"], [4, 8, 16, 32, 64, 128])
        self.assertEqual(manifest["formal_acceptance_size"], "insufficient-evidence")
        for path in directory.iterdir():
            self.assertLess(path.stat().st_size, MAX_BYTES)
            self.assertNotIn(VIEW_MARKER.encode(), path.read_bytes())
        for files in manifest["tables"].values():
            for entry in files:
                self.assertEqual(entry["sha256"], current_sha(directory / entry["file"]))
        quotas = {(r["visibility"], r["kind"]): (r["issued_questions"], r["unissued_questions"])
                  for r in self.rows(directory, "question_quotas")}
        self.assertEqual(quotas["visible", "type"], ("4", "0"))
        self.assertEqual(quotas["normal", "location"], ("0", "4"))
        self.assertEqual(quotas["normal", "binary"], ("4", "0"))
        comparisons = self.rows(directory, "comparisons")
        scopes = [json.loads(r["exact_scope"]) for r in comparisons if r["exact_scope"]]
        self.assertTrue(any(scope["treated_rows"] > scope["original_rows"] for scope in scopes))
        self.assertTrue(any(scope["dose_offset"] == 1 for scope in scopes if "dose_offset" in scope))
        self.assertTrue(all(r["exact_scope"] for r in comparisons if r["comparison"].startswith("context-dose-")))
        coverage = next(r for r in self.rows(directory, "operations") if r["visibility"] == "visible" and
                        r["budget_divisor"] == "8" and r["comparison"] == "context-dose-near1")
        self.assertEqual(coverage["varying_seed_scope"], "1")
        observed = self.rows(directory, "observed")
        self.assertTrue(any(float(r["mean_delta"]) < 0 for r in observed if r["mean_delta"]))
        self.assertTrue(any(r["observed_allocation_no_interval_reason"] == "no-eligible-question"
                            for r in observed if r["metric"] == "location/strict-correct"))
        scenarios = self.rows(directory, "scenarios")
        self.assertEqual(set(r["allocation"] for r in scenarios),
                         {"observed-allocation", "8-per-class", "16-per-class", "32-per-class",
                          "64-per-class", "128-per-class"})
        decisions = self.rows(directory, "decisions")
        self.assertEqual({float(r["effect"]) for r in decisions if r["decision"] == "centered-direction"},
                         {-.1, -.05, -.02, 0., .02, .05, .1})
        self.assertEqual({float(r["effect"]) for r in decisions if r["decision"] == "centered-normal-alarm-gate"},
                         {0., .02, .04})
        self.assertTrue(all(sum(int(r[key]) for key in ("support_trials", "oppose_trials", "inconclusive_trials"))
                            == 256 for r in decisions))

    def test_rejects_wrong_analysis_and_each_changed_artifact(self):
        directory = self.root / self._testMethodName
        for name in ("evidence.json", "summary.json", "scenarios.json", "POWER.md"):
            with self.subTest(name=name):
                path = self.source / name
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\n")
                    with self.assertRaisesRegex(ValueError, "artifact hash or byte count"):
                        export(self.source, self.evidence_sha, directory)
                finally:
                    path.write_bytes(original)
                self.assertFalse(directory.exists())
        path = self.source / "evidence.json"
        try:
            digest = write_json(path, dict(self.evidence, analysis="effects"))
            with self.assertRaisesRegex(ValueError, "development-design power evidence"):
                export(self.source, digest, directory)
        finally:
            write_json(path, self.evidence)
        self.assertFalse(directory.exists())

    def test_csv_chunks_keep_header_and_size_limit(self):
        directory = self.root / self._testMethodName
        directory.mkdir()
        with patch("diagnostics.power_export.MAX_BYTES", 160):
            files = _csv(directory, "question_quotas", [("visible", "widget", "type", 4, 4, 0)] * 10)
        self.assertGreater(len(files), 1)
        self.assertEqual(sum(entry["rows"] for entry in files), 10)
        for entry in files:
            path = directory / entry["file"]
            self.assertLess(path.stat().st_size, 160)
            self.assertTrue(path.read_text().startswith("visibility,category,kind,"))
            self.assertEqual(current_sha(path), entry["sha256"])


if __name__ == "__main__":
    unittest.main()
