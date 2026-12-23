"""Independent controls for the four-column power diagnostic."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics.effects_stats import View, pair
from diagnostics.power import Study
from diagnostics.power_primary import COLUMNS, METRIC, design_matrix, report_joint


def observations():
    views = [View(str(i), f"object{i}", str(i), str(i//4), "0", "visible", "tiny") for i in range(8)]
    studies = {}
    for col, (selector, divisor) in enumerate(COLUMNS):
        key = Study(selector, divisor, "visible", "defect-remove", pair("ordinary", "target", "matched"), None)
        studies[key] = {v.view: ({} if col == i else {METRIC: SimpleNamespace(delta=(i % 3 - 1)/3)})
                        for i, v in enumerate(views)}
    return views, studies


class PrimaryTests(unittest.TestCase):
    def test_four_cells_with_distinct_eligibility(self):
        views, studies = observations()
        categories, delta, n, coverage, masks = design_matrix(views[::-1], studies)
        self.assertEqual(masks, {"1111": 4, "0111": 1, "1011": 1, "1101": 1, "1110": 1})
        self.assertEqual([v["comparable"] for v in coverage], [7]*4)
        self.assertEqual(categories, ["0"]*4 + ["1"]*4)
        self.assertEqual(coverage[0]["by_class"], {"0": 3, "1": 4})
        self.assertTrue(np.all(delta[n == 0] == 0))
        self.assertEqual((delta[1, 0], n[1, 0]), (0, 1))
        self.assertEqual((delta[1, 1], n[1, 1]), (0, 0))

    def test_identical_columns_are_not_independent_trials(self):
        categories = [str(i//4) for i in range(48)]
        delta = np.tile(np.array([-1/3, 0., 1/3, 0.]), 12)
        matrix = np.repeat(delta[:, None], 4, axis=1)
        with patch("diagnostics.power_stats.PER_CLASS", (4, 16)):
            _, result = report_joint(categories, matrix, np.ones_like(matrix), outer=70, inner=160)
        for row in result:
            self.assertEqual(row["primary_5pp_by_column"], [row["primary_5pp_joint"]]*4)
        self.assertTrue(any(0 < row["primary_5pp_joint"]["probability"] < 1 for row in result))

    def test_no_eligible_or_constant_arm_cannot_pass(self):
        categories, matrix, counts, *_ = design_matrix(*observations())
        for missing in (True, False):
            counts[:, 0] = 0 if missing else 1
            matrix[:, 0] = 0 if missing else -1
            _, results = report_joint(categories, matrix, counts, outer=12, inner=32)
            self.assertTrue(all(x["primary_5pp_joint"]["probability"] == 0 for x in results))

    def test_reject_duplicate_units_and_impossible_transitions(self):
        views, studies = observations()
        with self.assertRaises(ValueError):
            design_matrix(views + views[:1], studies)
        next(iter(studies.values()))["3"][METRIC].delta = .125
        with self.assertRaises(ValueError):
            design_matrix(views, studies)
