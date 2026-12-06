"""Run the portable part of the original GPU39 report verification on every PR."""

import hashlib
import json
from pathlib import Path
import sys
import unittest


EXPERIMENTS = Path(__file__).resolve().parents[1] / "topics/projects/fourier-backbone-landscape/experiments"
BASELINES = EXPERIMENTS / "E003-llava-baseline-comparison"
DIAGNOSTICS = BASELINES / "diagnostics"
sys.path.insert(0, str(DIAGNOSTICS))
import diag_report_tables


class FourierRecordsTest(unittest.TestCase):
    def test_frozen_diagnostic_hashes(self):
        records = DIAGNOSTICS / "records"
        facts = json.loads((records / "report-facts.json").read_bytes())
        for directory, hashes in [(DIAGNOSTICS, facts["files"]), (records, facts["records"])]:
            for filename, expected in hashes.items():
                with self.subTest(filename=filename):
                    self.assertEqual(hashlib.sha256((directory / filename).read_bytes()).hexdigest(), expected)

    def test_archived_report_tables(self):
        report = (BASELINES / "DIAGNOSTICS-REPORT-GPU39.md").read_text(encoding="utf-8")
        lines = report.split("\n")
        facts = json.loads(diag_report_tables.FACTS.read_bytes())
        tables = diag_report_tables.all_tables(facts)
        blocks = list(diag_report_tables.blocks(report))
        self.assertCountEqual([name for name, _, _ in blocks], tables.keys())
        for name, start, end in blocks:
            # This single table probes absolute source snapshot paths on gpu39.
            if name == "code_hashes":
                continue
            with self.subTest(table=name):
                self.assertEqual(lines[start:end], tables[name])
                if name in diag_report_tables.TABLE_HEADS:
                    self.assertEqual(lines[start - 2:start], diag_report_tables.TABLE_HEADS[name])
