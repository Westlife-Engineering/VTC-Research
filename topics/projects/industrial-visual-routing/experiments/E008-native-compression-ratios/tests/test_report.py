"""Tests of the report generator that need neither a GPU nor the run tree.

    PYTHONPATH=. python -B -m unittest discover -s tests
"""
from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from e008 import report
from e008.collect import curve_rows, owed_products
from test_collect import split_for


def write(folder, name, rows):
    with (Path(folder) / name).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return Path(folder) / name


def readings(dataset, config, fraction, micro, auroc=0.8):
    return dict(dataset=dataset, fraction=fraction, config=config, micro=micro, fp=40, tp=micro + 300, auroc=auroc, ap=0.85)


INTERVAL = dict(dataset="", fraction="", config="", comparator="", comparator_fraction="", metric="", draws=2000, seed=42)


class IntervalTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        rows = [readings("VisA", "D", f"1/{d}", 300) for d in (2, 4)]
        rows += [readings("VisA", "P61_160510", "1/2", 303), readings("VisA", "P61_160510", "1/4", 301, auroc=0.8002)]
        write(self.folder.name, "curve.csv", rows)
        write(self.folder.name, "intervals.csv", [
            dict(INTERVAL, dataset="VisA", fraction="1/2", config="P61_160510", comparator="D", comparator_fraction="1/2",
                 metric="micro", delta=3, delta_low=-3.5, delta_high=8.25, share_up=0.86, share_down=0.14, excludes_zero="False"),
            dict(INTERVAL, dataset="VisA", fraction="1/4", config="P61_160510", comparator="D", comparator_fraction="1/4",
                 metric="micro", delta=1, delta_low=0.2, delta_high=4.0, share_up=0.97, share_down=0.03, excludes_zero="True"),
            dict(INTERVAL, dataset="VisA", fraction="1/4", config="P61_160510", comparator="D", comparator_fraction="1/4",
                 metric="auroc", delta=0.0002, delta_low=0.000002, delta_high=0.004, share_up=0.97, share_down=0.03, excludes_zero="True")])

    def test_a_flag_is_read_as_a_flag(self):
        rows = report.table("intervals.csv", self.folder.name)
        self.assertEqual([r["excludes_zero"] for r in rows], [False, True, True])

    def test_an_interval_across_zero_is_not_starred(self):
        data = report.Data(self.folder.name)
        across = data.text("VisA", 2, "P61_160510", "D", 2, "micro")
        self.assertEqual(across, "+3 [−4, +8]")
        self.assertFalse(data.delta("VisA", 2, "P61_160510", "D", 2, "micro")[3])
        self.assertTrue(data.text("VisA", 4, "P61_160510", "D", 4, "micro").endswith("*"))

    def test_an_end_too_small_to_print_says_so(self):
        data = report.Data(self.folder.name)
        self.assertTrue(data.tiny)
        self.assertIn("≈0", data.text("VisA", 4, "P61_160510", "D", 4, "auroc", digits=2))
        self.assertIn("≈0", report.how(data))

    def test_number(self):
        self.assertEqual([report.number(v, d) for v, d in ((0.3, 0), (-0.04, 0), (12.0, 0), (0.0, 0), (-0.0004, 2))],
                         ["+0.3", "−0.04", "+12", "0", "≈0"])
        self.assertEqual(report.number(4.5031, 2), "+4.50")


class TableTest(unittest.TestCase):
    def test_the_full_input_row_keeps_every_row(self):
        keep = np.array([486, 486])
        test = split_for(keep, np.ones(2), np.ones(2), True)
        test.label[1] = True  # one normal and one anomalous test image
        entry = dict(arms=["D"], cal=split_for(keep, np.zeros(2), np.ones(2), True), test=test)
        row = next(r for r in curve_rows("VisA", 4, entry)[0] if r["config"] == "D")
        self.assertEqual((row["kept_rows_min"], row["kept_rows_max"], row["kept_share_mean"]), (1369, 1369, 1.0))

    def test_two_datasets_measured_at_different_fractions_can_be_described(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [readings("VisA", "P61_160510", f"1/{d}", 300) for d in (2, 16)] + [readings("MVTec", "P61_160510", "1/2", 70)]
            write(folder, "curve.csv", rows)
            text = report.done_what(report.Data(folder))
        self.assertIn("VisA 上 1/2、1/16，MVTec AD 上 1/2", text)
        self.assertIn("SETS 在 1/3 处没有测", text)

    def test_a_product_that_owes_an_arm_is_left_out(self):
        # product b has the readings of every fraction but not the paper baseline product a has
        def row(category, arms):
            mine = dict(category=category)
            for d in (2, 3):
                mine.update({f"kept_{d}": "486", **{f"{key}@{d}": "1" for key in ("cp", "x41", "x41_plain", "x178", "x178_plain", "x180", "x180_plain")}})
                mine.update({f"s_{arm}@{d}": "0.5" for arm in arms})
            return mine
        rows = [row("a", ("AP192", "RAND")), row("b", ("AP192",))]
        self.assertEqual(owed_products(rows, ["a", "b"], list(rows[0])), {"b": ["1/2（RAND）", "1/3（RAND）"]})
        self.assertEqual(owed_products(rows[:1] + [row("b", ("AP192", "RAND"))], ["a", "b"], list(rows[0])), {})

    def test_readings_on_the_threshold_point_are_counted(self):
        # calibration 0, 0, 1: the threshold is 1, the only calibration reading on that grid point, so a
        # test reading on it alarms with probability one half. The two test readings on it do not alarm.
        keep = np.full(3, 486)
        cal, test = split_for(keep, np.zeros(3), np.ones(3), True), split_for(keep, np.zeros(3), np.ones(3), True)
        cal.scores[:, 0], test.scores[:, 0] = [0, 0, 1], [1, 1, 0.5]
        test.label = np.array([1, 0, 1])
        row = next(r for r in curve_rows("VisA", 4, dict(arms=["D"], cal=cal, test=test))[0] if r["config"] == "D")
        self.assertEqual((row["micro"], row["micro_on_cut"], row["micro_on_cut_equal"], row["micro_on_cut_alarmed"], row["micro_tie_sd"],
                          row["fp"], row["normal_on_cut"], row["normal_on_cut_equal"], row["normal_on_cut_alarmed"], row["normal_tie_sd"]),
                         (0, 1, 1, 0, 0.0, 0, 1, 1, 0, 0.0))
        # a tied reading that is not equal to the threshold alarms or not by noise: one half here, as the
        # calibration set has no other reading on that point
        test.scores[:, 0] = [1 + 1e-9, 1, 0.5]
        row = next(r for r in curve_rows("VisA", 4, dict(arms=["D"], cal=cal, test=test))[0] if r["config"] == "D")
        self.assertEqual((row["micro"], row["micro_on_cut_equal"], row["micro_on_cut_alarmed"], row["micro_tie_sd"]),
                         (1, 0, 1, 0.5))

    def test_the_tie_table_joins_both_sides_of_a_difference(self):
        tie = dict(micro_on_cut=10, micro_on_cut_equal=6, micro_on_cut_alarmed=4, micro_tie_sd=2.0, normal_on_cut=5, normal_on_cut_equal=3,
                   normal_on_cut_alarmed=2, normal_tie_sd=1.5)
        with tempfile.TemporaryDirectory() as folder:
            rows = [dict(readings("VisA", "P61_160510", "1/2", 300), **tie),
                    dict(readings("VisA", "D", "1/2", 290), **dict(tie, micro_tie_sd=1.0, normal_tie_sd=0.5)),
                    dict(readings("VisA", "AP192", "1/2", 280), **dict(tie, micro_tie_sd=3.0, normal_tie_sd=0.0))]
            write(folder, "curve.csv", rows)
            data = report.Data(folder)
            ties = report.tie_rows(data)
            got = {r["config"]: r for r in ties}
            self.assertEqual([r["config"] for r in ties], ["P61_160510", "D", "AP192"])
            self.assertEqual(got["AP192"]["difference_micro_tie_sd"], round(math.hypot(2.0, 3.0), 3))
            self.assertEqual(got["AP192"]["difference_fp_tie_sd"], 1.5)
            self.assertEqual(got["D"]["difference_micro_tie_sd"], "")
            self.assertIn("3.6 / 1.5", report.tie_table(data, "VisA", ties))
            self.assertEqual(report.range_of(ties, "micro_tie_sd", 1), "1.0–3.0")


if __name__ == "__main__":
    unittest.main()
