"""Check the E002 planning diagnostic with synthetic receipts and exact edge cases."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics.power import analyze
from diagnostics.power_stats import simulate, zero_event_upper
from test_effects import _item, _result


def _study(result, **fields):
    matches = [row for row in result["studies"] if all(row[key] == value for key, value in fields.items())]
    if len(matches) != 1:
        raise AssertionError(f"{fields}: {len(matches)} matching study rows")
    return matches[0]


class PowerTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "power"
        for target, value in (("diagnostics.power.OUTER_DRAWS", 16), ("diagnostics.power.BOOTSTRAPS", 60),
                              ("diagnostics.power_stats.PER_CLASS", (4, 32))):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_generation_seed_pairing_and_shared_missing_eligibility(self):
        one = _item(0, "visible", both=False)
        two = _item(1, "visible", both=False)
        three = _item(2, "visible", both=False)
        example = next(row for row in two["plan"]["trace"] if
                       (row["name"], row["divisor"], row["seed"]) == ("defect-add", 8, 44))
        targeted = next(arm["path_id"] for arm in example["arms"] if arm["name"] == "target")
        answer = two["questions"][1]
        answer["answers"][targeted] = _result(two["plan"]["unique"][targeted], (4, 6), ("A", "B"), "A", 2.)
        answer["replays"].pop(targeted, None)

        example = next(row for row in three["plan"]["trace"] if
                       (row["name"], row["divisor"], row["seed"]) == ("defect-add", 8, 42))
        targeted = next(arm["path_id"] for arm in example["arms"] if arm["name"] == "target")
        answer = three["questions"][1]
        answer["answers"].pop(targeted)
        answer["replays"].pop(targeted, None)
        result = analyze(iter([one, two, three]), 1., .125, self.path)
        self.assertEqual(result, json.loads((self.path / "summary.json").read_text()))
        self.assertEqual((result["objects"], result["pairs"], result["complete_design"]), (3, 0, False))
        self.assertEqual(result["formal_acceptance_size"], "insufficient-evidence")
        self.assertEqual(set(result["unidentifiable"]),
                         {"same-view-defect-and-structure", "relation", "structure", "latency"})

        data = json.loads((self.path / "scenarios.json").read_text())
        study = _study(data, visibility="visible", selector="uniform", divisor=8, comparison="defect-add",
                       contrast="target-vs-ordinary")
        metric = study["metrics"]["type/strict-correct"]
        pilot = metric["pilot"]
        self.assertEqual((pilot["candidate_objects"], pilot["eligible_objects"], pilot["observed_objects"]), (3, 3, 2))
        self.assertAlmostEqual(pilot["mean_delta"], 1 / 6)
        self.assertAlmostEqual(pilot["transitions"]["zero_to_one_views"], 2 / 3)
        self.assertAlmostEqual(pilot["transitions"]["one_to_zero_views"], 1 / 3)
        self.assertTrue(metric["projections"][0]["pilot_outcome_variation_identified"])
        self.assertIsNone(study["metrics"]["location/strict-correct"]["projections"][0]["empirical_center"])

    def test_normal_threshold_uses_strict_greater_than_and_calibration_remains_fixed(self):
        normal = [_item(i, "normal", both=False) for i in (0, 1)]
        for index, item in enumerate(normal):
            short = next(s["path_id"] for s in item["plan"]["starts"] if s["divisor"] == 8)
            answer = item["questions"][0]
            answer["answers"][short] = _result(item["plan"]["unique"][short], (4, 6), ("Yes", "No"), "No", 1. + index)
            answer["replays"].pop(short, None)
        summary = analyze(iter(normal), 1., .125, self.path)
        self.assertEqual(summary["threshold"], 1.)
        self.assertTrue((self.path / "POWER.md").read_text().startswith("# E002"))
        data = json.loads((self.path / "scenarios.json").read_text())
        study = _study(data, visibility="normal", selector="uniform", divisor=8, comparison="full-vs-original",
                       contrast="original-vs-full")
        tau = study["metrics"]["binary/fixed-threshold-false-alarm"]
        strict = study["metrics"]["binary/strict-false-alarm"]
        self.assertTrue(tau["normal_gate"])
        self.assertFalse(strict["normal_gate"])
        self.assertEqual(tau["pilot"]["mean_delta"], .5)
        self.assertEqual(strict["pilot"]["mean_delta"], 0.)
        self.assertEqual(tau["pilot"]["objects_with_any_adverse_flip"], 1)
        self.assertEqual(strict["pilot"]["zero_adverse_event_upper"], zero_event_upper(2))

    def test_variationless_or_missing_pairs_never_receive_an_informative_interval(self):
        classes = ["a"] * 4 + ["b"] * 4
        totals = np.zeros((8, 2))
        denominators = np.zeros_like(totals)
        denominators[:, 0] = 1
        projections, _ = simulate(classes, totals, denominators, [1, 1], [False, False], {}, outer=12, inner=100)
        for metric in projections:
            for scenario in metric:
                self.assertFalse(scenario["pilot_outcome_variation_identified"])
                self.assertEqual(scenario["interval_available"]["probability"], 0.)
                self.assertEqual(scenario["empirical_direction"]["inconclusive"]["probability"], 1.)
        self.assertEqual(projections[0][0]["empirical_center"], 0.)
        self.assertIsNone(projections[1][0]["empirical_center"])
        self.assertGreater(zero_event_upper(182), .02)
        self.assertLessEqual(zero_event_upper(183), .02)

    def test_joint_draws_keep_identical_question_outcomes_identical(self):
        classes = ["a"] * 4 + ["b"] * 4
        delta = np.array([0., 0., 1., 1., 0., 1., 1., 1.])
        totals = np.repeat(delta[:, None], 3, axis=1)
        per_metric, joint = simulate(classes, totals, np.ones_like(totals), [1, 1, 1],
                                     [False, False, False], {"same": [0, 1, 2]}, outer=32, inner=300)
        for index, scenario in enumerate(joint["same"]):
            self.assertEqual(scenario["empirical_all_auto_expected_directions"],
                             per_metric[0][index]["empirical_direction"]["support"])
            self.assertEqual(scenario["all_auto_ci_width_at_most_four_pp"],
                             per_metric[0][index]["width_at_most_four_pp"])
        self.assertEqual(per_metric[0], per_metric[1])
        self.assertEqual(per_metric[1], per_metric[2])

    def test_repeated_view_is_rejected_but_repeated_physical_object_is_clustered(self):
        first = _item(0, "visible", both=False)
        another_view = _item(1, "visible", both=False)
        another_view["plan"]["case"]["piece"] = first["plan"]["case"]["piece"]
        another_view["plan"]["pair"]["visible_group_id"] = first["plan"]["case"]["piece"]
        with self.assertRaisesRegex(ValueError, "Duplicate view"):
            analyze([first, deepcopy(first)], 1., .125, self.path)
        self.assertFalse(self.path.exists())
        summary = analyze([first, another_view], 1., .125, self.path)
        self.assertEqual((summary["objects"], summary["views"]), (1, 2))

    def test_rejects_out_of_scope_input_before_parsing_any_scores(self):
        item = _item(0, "visible", both=False)
        item["plan"]["case"]["split"] = "sealed-review"
        item["questions"][0]["answers"] = None
        with self.assertRaisesRegex(ValueError, "only development"):
            analyze([item], 1., .125, self.path)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
