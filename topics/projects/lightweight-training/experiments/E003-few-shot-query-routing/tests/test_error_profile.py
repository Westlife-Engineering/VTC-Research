"""Synthetic locked questions for near misses and exact-answer overlap."""
import unittest
from unittest.mock import patch

import engine as e
from error_profile import (Case, Comparison, analyze, arm_counts, compare_cases, core_design,
                           near_misses, read_answer, type_profile)
from lt.score_io import NONE
from test_utilization import fixture


_VIS = dict(letters="AB", option_ids={"A": "Yes", "B": "No"}, target=0, answer="A")
_DETAIL = dict(letters="ABC", option_ids={"A": "true", "B": "wrong", "C": NONE}, target=0, answer="A")


def vis(letter="A", logits=(4, 1), first_id=70):
    return read_answer(_VIS, dict(pred=letter, logits=logits, first_id=first_id), "vis")


def detail(letter="A", logits=(4, 1, 0), first_id=71):
    return read_answer(_DETAIL, dict(pred=letter, logits=logits, first_id=first_id), "type")


def case(v=None, t=None, l=None, product="part"):
    return Case(product, (v or vis(), t or detail(), l or detail()))


class ErrorProfileTest(unittest.TestCase):
    def test_exact_one_error_and_fixed_gap_boundary(self):
        cases = [
            case(),
            case(v=vis("B", (2, 3))),
            case(t=detail("C", (2, 2.125, 4))),
            case(t=detail("?", (2, 1, 0))),
            case(l=detail("B", (2, 2.25, 1))),
            case(v=vis("?", (2, 1)), t=detail("B", (1, 2, 0))),
        ]
        wide = arm_counts(cases, arm="base", k=16)
        self.assertEqual([wide[k] for k in ("raw_joint", "correct_011", "correct_101",
                                            "correct_110", "sole_error", "correct_001")], [1, 1, 2, 1, 4, 1])
        v, t, l = list(near_misses(cases, arm="base", k=16))
        self.assertIsNone(v["still_wrong_without_none"])
        self.assertEqual((t["n_sole_error"], t["raw_negative"], t["raw_invalid"],
                          t["still_wrong_without_none"], t["wrong_candidate_gap_lt_zero"]), (2, 1, 1, 1, 1))
        self.assertEqual((t["none_gap_gt_0_125"], t["wrong_specific_gap_gt_0_125"]), (1, 0))
        self.assertEqual((l["raw_wrong_specific"], l["wrong_specific_gap_gt_0_125"]), (1, 1))
        tied = detail("C", (1, 1, 2))
        self.assertEqual((tied.forced, tied.wrong_specific_gap), ("true", 0))

    def test_overlap_distinguishes_exact_wrong_tokens_and_near_miss_sets(self):
        wrong = detail("B", (1, 2, 0))
        left = [case(t=wrong), case(v=vis("?", first_id=10)), case(v=vis("?", first_id=10)), case()]
        right = [case(t=wrong), case(v=vis("?", first_id=11)), case(), case()]
        aggregate, near = compare_cases(left, right)
        joint, visibility = aggregate[:2]
        self.assertEqual((joint["both_correct"], joint["both_wrong"], joint["same_wrong"],
                          joint["correct_jaccard"], joint["rescued"]), (1, 2, 1, .5, 1))
        self.assertEqual((visibility["both_wrong"], visibility["same_wrong"]), (1, 0))
        self.assertEqual((near[0]["base_error_corrected"], near[0]["both_sole_error_same_answer"]), (1, 0))
        self.assertEqual((near[1]["both_sole_error"], near[1]["both_sole_error_same_answer"]), (1, 1))

    def test_type_distribution_uses_candidate_exposure_and_raw_type_cohort(self):
        cases = [
            case(t=detail("C", (4, 0, 6))),
            case(t=detail("B", (1, 3, 0))),
            case(v=vis("B", (1, 2)), t=detail("B", (1, 3, 0))),
        ]
        dist, conf = type_profile(cases, arm="base", k=16, by_product=True)
        wrong = next(r for r in dist if r["scope"] == "all_products" and r["cohort"] == "sole_type_error"
                     and r["label"] == "wrong")
        self.assertEqual((wrong["candidate_n"], wrong["true_n"], wrong["predicted_n"], wrong["wrong_prediction_n"]),
                         (2, 0, 1, 1))
        product = [r for r in conf if r["scope"] == "product:part" and r["cohort"] == "sole_type_error"]
        self.assertEqual([(r["true_type"], r["predicted_type"], r["n"]) for r in product],
                         [("true", "true", 1), ("true", "wrong", 1)])

    def test_verified_layout_and_prompt_guards(self):
        panel, _ = fixture()
        for row in panel.rows:
            row["category"] = "part"
        names, pair = ("base", "other"), (Comparison("training", "base", "other"),)
        tables, checks = analyze(panel, names, pair)
        self.assertEqual(([r["raw_joint"] for r in tables["arms"]], checks[0]["selection_identical"]), ([2, 2], 6))
        pred = panel.pred["other"]["group-0-vis"]
        with patch.dict(pred, {"prompt_sha256": e.sha("different prompt")}):
            with self.assertRaisesRegex(ValueError, "option or prompt drift"):
                analyze(panel, names, pair)
        item = panel.layout["other"]["group-0"]
        with patch.dict(item, {"a_sha256": e.sha("different support")}):
            with self.assertRaisesRegex(RuntimeError, "a_sha256 drift"):
                analyze(panel, names, pair)
        panel.split = "dev2"
        with self.assertRaisesRegex(RuntimeError, "expected unique verified dev1 arms"):
            analyze(panel, names, pair)

    def test_core_covers_both_budgets_and_uses_fixed_families(self):
        names, pairs = core_design()
        self.assertEqual(len(set(names)), 16)
        self.assertEqual(len(set(pairs)), 28)
        self.assertEqual({p.kind for p in pairs}, {"routing", "head", "training", "budget"})
