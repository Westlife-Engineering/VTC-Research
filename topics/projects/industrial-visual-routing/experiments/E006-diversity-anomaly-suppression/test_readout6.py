"""Synthetic CPU checks for the E006 diagnostic readout tables."""

from itertools import product
import json
import unittest

import numpy as np

from readout6 import OFFSETS, tables
from statistics6 import analyze, calibrate
from stats_tables6 import EPSILON


ARM_IDS = ("ST", "AN", "B2", "B3", "PatchCore224", "AnomalyDINO672")


def row(ident, phase, category, label, dataset):
    return dict(id=ident, split=phase, category=category, group_id=ident,
                source=dataset, gold=label > 0, micro=label == 1)


def fixture(dataset="VisA"):
    cal, scores, test, observed = [], [], [], []
    scores_at_cut = np.array([1., 1., 0., 1., 50., 100.])
    for category in ("p", "q"):
        for i in range(20):
            cal.append(row(f"cal-{category}-{i}", "cal", category, 0, dataset))
            scores.append(scores_at_cut if i >= 17 else scores_at_cut - 2.)
        examples = [
            (.5, .5, 0), (2., -1., 0), (1., 0., 0), (0., -EPSILON, 0),
            (.5, .5, 1), (1.5, -.5, 1), (1., 0., 1), (0., EPSILON, 1),
            (2., 2., 2),
        ]
        if category == "q":
            examples = [item for item in examples if not item[2] == 1]
        for i, (base, variant, y) in enumerate(examples):
            test.append(row(f"test-{category}-{i}", "test", category, y, dataset))
            observed.append((base, base, variant, base, 50 + variant, 100 + base))
    return cal, np.array(scores), test, np.array(observed)


def match(rows, **props):
    selected = [item for item in rows if all(item[key] == wanted for key, wanted in props.items())]
    if len(selected) != 1:
        raise AssertionError((props, selected))
    return selected[0]


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.cal, self.ca, self.test, self.te = fixture()
        self.frozen = calibrate("VisA", self.cal, self.ca, arm_ids=ARM_IDS)

    def readout(self, **kwargs):
        return tables(self.frozen, self.cal, self.ca, self.test, self.te, **kwargs)

    def test_strict_own_cut_and_symmetrical_decomposition(self):
        output = self.readout(focus_arms=("B3",))
        data = output["readout_attribution"]
        micro = match(data, category="p", left="B2", right="ST", subset="micro")
        self.assertEqual((micro["left_threshold"], micro["right_threshold"]), (0., 1.))
        self.assertEqual((micro["left_alarms"], micro["right_alarms"]), (2, 1))
        self.assertEqual((micro["rescued"], micro["lost"], micro["net_correct"]), (2, 1, 1))
        self.assertEqual((micro["left_only_equal_score"], micro["right_only_equal_score"]), (1, 0))
        self.assertEqual((micro["left_only_epsilon_sensitive"], micro["right_only_epsilon_sensitive"]),
                         (1, 0))
        self.assertEqual((micro["left_score_right_cut_alarms"], micro["right_score_left_cut_alarms"]),
                         (0, 3))
        self.assertEqual((micro["score_step_at_right_cut"], micro["score_step_at_left_cut"]), (-1, -1))
        self.assertEqual((micro["threshold_step_at_right_score"], micro["threshold_step_at_left_score"]),
                         (2, 2))
        self.assertEqual((micro["score_term"], micro["threshold_term"]), (-1., 2.))
        normal = match(data, category="p", left="B2", right="ST", subset="normal")
        self.assertEqual((normal["left_only_alarm"], normal["right_only_alarm"]), (1, 1))
        self.assertEqual(normal["net_correct"], 0)
        self.assertEqual(normal["left_only_equal_score"], 1)
        self.assertEqual(normal["right_only_left_score_lower"], 1)
        empty = match(data, category="q", left="B2", right="ST", subset="micro")
        self.assertEqual((empty["n"], empty["left_threshold"], empty["right_threshold"]), (0, 0., 1.))
        self.assertIsNone(empty["expected_alarm_delta_at_05"])
        match(data, category="p", left="B3", right="AN", subset="micro")
        for item in data:
            self.assertNotIn(item["left"], ("PatchCore224", "AnomalyDINO672"))
            self.assertEqual(item["threshold_term"] + item["score_term"], item["alarm_delta"])
        self.assertEqual(len({tuple(item) for item in data}), 1)

    def test_shifted_cut_strict_at_both_boundaries(self):
        shifts = self.readout()["readout_epsilon"]
        def entry(left, right):
            return match(shifts, category="p", left="B2", right="ST",
                         left_offset=left, right_offset=right)
        exact = entry(0, 0)
        self.assertEqual((exact["micro_tp_delta"], exact["fp_delta"]), (1, 0))
        tight = entry(EPSILON, 0)
        self.assertEqual((tight["micro_rescued"], tight["micro_lost"], tight["micro_tp_delta"]),
                         (1, 1, 0))
        loose = entry(-EPSILON, 0)
        self.assertEqual((loose["micro_tp_delta"], loose["fp_delta"]), (2, 1))
        ref_loose = entry(0, -EPSILON)
        self.assertEqual((ref_loose["micro_tp_delta"], ref_loose["fp_delta"]), (0, -1))
        combinations = {tuple(item[key] for key in ("left_offset", "right_offset"))
                        for item in shifts if item["category"] == "ALL"
                        and item["left"] == "B2" and item["right"] == "AN"}
        self.assertEqual(combinations, set(product(OFFSETS, repeat=2)))

    def test_stability_agrees_with_main_table_and_all_independent_shifts(self):
        out = self.readout()
        stability = match(out["readout_stability"], arm="B2")
        main = analyze(self.frozen, self.cal, self.ca, self.test, self.te, reps=0)
        published = match(main["screening"], omitted="ALL", arm="B2")
        self.assertEqual(stability["frozen_status"], published["status"])
        self.assertEqual(stability["st_macro_auroc_delta"], published["st_auroc_delta"])
        for baseline in ("ST", "AN"):
            pair = match(main["paired_intervals"], left="B2", right=baseline)
            self.assertAlmostEqual(stability[f"{baseline.lower()}_micro_recall_delta_at_05"],
                                   pair["micro_at_05_delta"])
            self.assertAlmostEqual(stability[f"{baseline.lower()}_recall_delta_at_05"],
                                   pair["recall_at_05_delta"])
        omit = [row for row in main["screening"] if row["arm"] == "B2" and row["omitted"] != "ALL"]
        self.assertEqual(stability["omit_total"], 2)
        self.assertEqual(stability["omit_pass"], sum(row["status"] == "pass" for row in omit))
        self.assertEqual(stability["omit_blocked_products"], "p")
        counts = {"sync_pass": 0, "all_pass": 0}
        for left_offset, st_offset, an_offset in product(OFFSETS, repeat=3):
            dc = np.zeros(len(ARM_IDS))
            for arm, shift in (("B2", left_offset), ("ST", st_offset), ("AN", an_offset)):
                dc[ARM_IDS.index(arm)] = shift
            altered = self.ca + dc
            cal = calibrate("VisA", self.cal, altered, arm_ids=ARM_IDS)
            reference = analyze(cal, self.cal, altered, self.test, self.te, reps=0)
            gate = match(reference["screening"], omitted="ALL", arm="B2")
            counts["all_pass"] += gate["status"] == "pass"
            if left_offset == st_offset == an_offset:
                counts["sync_pass"] += gate["status"] == "pass"
                for baseline in ("ST", "AN"):
                    eps = match(out["readout_epsilon"], category="ALL", left="B2", right=baseline,
                                left_offset=left_offset, right_offset=left_offset)
                    self.assertEqual(eps["passes_reference_gate"], gate[f"{baseline.lower()}_pass"])
        self.assertEqual(stability["independent_pass"], counts["all_pass"])
        self.assertEqual(stability["synchronized_pass"], counts["sync_pass"])
        self.assertEqual((stability["independent_total"], stability["synchronized_total"]), (27, 3))

    def test_partial_missing_columns_and_changed_calibration_rejected(self):
        altered = self.te.copy()
        altered[0, ARM_IDS.index("B2")] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite or incomplete"):
            tables(self.frozen, self.cal, self.ca, self.test, altered)
        altered[:, ARM_IDS.index("B2")] = np.nan
        output = tables(self.frozen, self.cal, self.ca, self.test, altered)
        issues = match(output["readout_attribution"], category="ALL", subset="micro", left="B2", right="ST")
        self.assertEqual(issues["status"], "missing")
        self.assertIsNone(issues["score_term"])
        self.assertEqual(match(output["readout_stability"], arm="B2")["independent_evaluated"], 0)
        altered_ca = self.ca.copy()
        altered_ca[0, 0] -= 1
        with self.assertRaisesRegex(ValueError, "frozen thresholds changed"):
            tables(self.frozen, self.cal, altered_ca, self.test, self.te)

    def test_order_invariance_and_transfer_dataset(self):
        self.assertEqual(
            self.readout(),
            tables(self.frozen, self.cal[::-1], self.ca[::-1], self.test[::-1], self.te[::-1]),
        )
        json.dumps(self.readout(), allow_nan=False)
        cal, ca, test, te = fixture("MVTec")
        frozen = calibrate("MVTec", cal, ca, arm_ids=ARM_IDS)
        out = tables(frozen, cal, ca, test, te)
        self.assertEqual(out["readout_stability"], [])
        self.assertTrue(all(item["dataset"] == "MVTec" for item in out["readout_epsilon"]))
        self.assertTrue(all(item["passes_reference_gate"] is None for item in out["readout_epsilon"]))


if __name__ == "__main__":
    unittest.main()
