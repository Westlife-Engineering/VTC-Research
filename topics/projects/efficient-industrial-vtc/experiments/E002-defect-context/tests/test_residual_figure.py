"""Exercise the plot's estimates, missing intervals and joint denominators."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from residual_effects import export
from residual_figure import collect, estimate, extent
from test_residual_effects import triples


class ResidualFigureTests(unittest.TestCase):
    def test_signed_pairing_on_the_same_pool(self):
        rows = []
        with TemporaryDirectory() as d:
            root = Path(d)
            export(triples(), 0., 0., root)
            for name in ("d-visible-choices", "d-visible-detection", "d-normal-sham-alarms",
                         "d-paired-head-differences"):
                with (root/(name+".csv")).open(newline="", encoding="utf8") as f:
                    rows.extend(csv.DictReader(f))
        estimates, differences = collect(rows)
        prefix = ("defect-remove", "72", "common-editable", ("visible", "location"))
        self.assertEqual(len(estimates), 144)
        self.assertEqual(len(differences), 64)
        self.assertEqual(estimates[prefix+("local",)][0], 2)
        self.assertAlmostEqual(differences[prefix+("local",)][1], -200/3)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            collect(rows+rows)
        wrong = [dict(row, difference="-.2") if row.get("difference") else row for row in rows]
        with self.assertRaisesRegex(ValueError, "disagrees"):
            collect(wrong)

    def test_empty_is_not_zero(self):
        empty = dict(n="0", pieces="0", ci95_lo="", ci95_hi="", delta="", bootstrap_draws="0")
        self.assertEqual(estimate(empty, "delta"), (0, None, None, None))
        with self.assertRaisesRegex(ValueError, "empty"):
            estimate(dict(empty, delta="0"), "delta")
        self.assertEqual(estimate(dict(empty, n="1", pieces="1", delta="0"), "delta"), (1, 0, None, None))
        self.assertGreaterEqual(extent([(5, -83, -110, 1), (0, None, None, None)])[-1], 110)
