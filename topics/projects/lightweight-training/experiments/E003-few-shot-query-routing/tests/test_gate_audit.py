"""Synthetic visibility-gate, margin, overlap and threshold-lock cases."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from gate_audit import Answers, Route, analyze, candidate_margins, gate_counts, rescue_overlap
from lt.score_io import NONE
from test_utilization import fixture


def answers(alarm, joint, both_specific, threshold_alarm=None, threshold_joint=None):
    vis, exact, both = (np.asarray(v, dtype=bool) for v in (alarm, joint, both_specific))
    cutoff = vis if threshold_alarm is None else np.asarray(threshold_alarm, dtype=bool)
    cutoff_joint = exact if threshold_joint is None else np.asarray(threshold_joint, dtype=bool)
    return Answers(vis, exact, cutoff, cutoff_joint, np.column_stack([both, both]), both)


class GateAuditTest(unittest.TestCase):
    def test_forced_specific_uses_each_visibility_gate(self):
        x = answers(
            [0, 1, 1, 1, 1, 0], [0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0],
            threshold_alarm=[1, 1, 0, 1, 0, 1], threshold_joint=[0, 1, 0, 0, 0, 0],
        )
        counts = gate_counts(x, np.array(["visible"] * 4 + ["normal", "invisible"]))
        for name, count in {
            "n_visible": 4, "raw_joint": 1, "threshold_joint": 1, "both_without_none_correct": 3,
            "raw_forced_specific_joint": 2, "threshold_forced_specific_joint": 3,
            "raw_detected": 3, "threshold_detected": 3,
            "raw_alarm_raw_details_wrong": 2, "threshold_alarm_raw_details_wrong": 2,
            "raw_forced_rescued": 1, "threshold_forced_rescued": 2, "threshold_forced_lost": 0,
            "raw_alarm_specific_wrong": 1, "threshold_alarm_specific_wrong": 0,
            "raw_no_alarm_both_without_none": 1, "threshold_covers_raw_silent_both": 1,
            "raw_normal_fp": 1, "threshold_normal_fp": 0, "raw_invisible_fp": 0, "threshold_invisible_fp": 1,
        }.items():
            self.assertEqual(counts[name], count, name)

    def test_candidate_margin_handles_ties_and_no_wrong_candidate(self):
        q = dict(letters="ABC", option_ids={"A": NONE, "B": "different", "C": "correct"}, target=2)
        self.assertEqual(candidate_margins(q, [5, 3, 3]), dict(vs_none=-2, vs_wrong_specific=0))
        q = dict(letters="AB", option_ids={"A": NONE, "B": "correct"}, target=1)
        self.assertEqual(candidate_margins(q, [-2, -2]), dict(vs_none=0, vs_wrong_specific=None))

    def test_overlap_uses_only_visible_workpieces_where_own_t1_was_wrong(self):
        left, right = Route("l", "l3", "l4"), Route("r", "r3", "r4")
        scored = dict(
            l=answers([0, 1, 0, 1, 0], [0, 0, 0, 1, 0], [1, 0, 0, 1, 0]),
            l3=answers([1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [1] * 5),
            r=answers([0, 0, 1, 0, 0], [0] * 5, [0, 1, 1, 0, 0]),
            r3=answers([0, 1, 1, 0, 1], [0, 1, 1, 0, 1], [1] * 5),
        )
        summary, strata, cases = rescue_overlap(left, right, scored,
            np.array([1, 1, 1, 1, 0], dtype=bool), list("abcde"))
        self.assertEqual([summary[k] for k in ("left_rescued", "right_rescued", "both_rescued",
                                                "left_only", "right_only", "either_rescued")], [2, 2, 1, 1, 1, 3])
        self.assertEqual([summary[k] for k in ("left_rescue_denominator", "right_rescue_denominator")], [3, 4])
        self.assertEqual([(r["workpiece"], r["left_rescued"], r["right_rescued"]) for r in cases],
                         [("a", 1, 0), ("b", 1, 1), ("c", 0, 1)])
        left_common, right_common = [r for r in strata if r["cohort"] == "both"]
        self.assertEqual(left_common["alarm_and_not_both_correct"], 1)
        self.assertEqual(right_common["silent_and_both_correct"], 1)

    def test_silent_trace_and_locked_dev2_thresholds(self):
        panel, _ = fixture()
        panel.specs["t4"] = deepcopy(panel.specs["other"])
        panel.layout["t4"] = deepcopy(panel.layout["other"])
        panel.pred["t4"] = deepcopy(panel.pred["other"])
        for item in panel.layout["t4"].values():
            item["arm"] = "t4"
        for item in panel.pred["t4"].values():
            item["route"] = "t4"
        for field in ("type", "loc"):
            item = panel.pred["base"][f"group-0-{field}"]
            item.update(pred="C", first_id=2, logits=[3, 3, 4])
        routes = [Route("base", "other", "t4", ())]
        dev1, summary = analyze(panel, routes)
        focus = [r for r in dev1["silent_cases"] if r["focus_arm"] == "base"]
        self.assertEqual(len(focus), 1)
        self.assertEqual(focus[0]["empty_state"], "both_empty")
        self.assertEqual((focus[0]["t1_raw_joint"], focus[0]["t3_p0_raw_joint"], focus[0]["t4_raw_joint"]), (0, 1, 1))
        margins = next(r for r in dev1["silent_margins"] if r["focus_arm"] == "base"
                       and r["empty_state"] == "both_empty" and r["field"] == "type"
                       and r["opponent"] == "wrong_specific")
        self.assertEqual((margins["n"], margins["lower"], margins["tied"], margins["higher"]), (1, 0, 1, 0))
        with self.assertRaisesRegex(RuntimeError, "sealed dev1 threshold drift"):
            analyze(panel, routes, expected_dev1_thresholds={})

        panel.split = "dev2"
        with self.assertRaisesRegex(RuntimeError, "missing locked dev1 threshold"):
            analyze(panel, routes)
        panel.thresholds = {name: dict(lock, value=99) for name, lock in summary["thresholds"].items()}
        with patch("gate_audit.stats._threshold", side_effect=AssertionError("unexpected dev2 calibration")):
            replay, evidence = analyze(panel, routes)
        self.assertEqual(evidence["threshold_source"], "locked_dev1")
        self.assertEqual(evidence["thresholds"], panel.thresholds)
        self.assertTrue(all(r["threshold_forced_specific_joint"] == 0 for r in replay["gates"]))
