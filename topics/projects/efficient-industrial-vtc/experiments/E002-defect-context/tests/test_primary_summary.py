"""Synthetic checks for the frozen co-primary denominator and background signs."""
import unittest
from types import SimpleNamespace

from diagnostics.primary_summary import (background_coverage, backgrounds, check_denominators, indexed, interval_status,
                                         joint_status)


class PrimarySummaryTests(unittest.TestCase):
    def test_editor_eligibility_precedes_location_truth(self):
        coverage = dict(n=12, planned=12, eligible=10, observed_all_questions=10)
        stat = dict(n=7, pieces=7, effects=dict(correct_strict=dict(mean=-1/7, ci95=[-.3, 0])))
        effect = dict(eligible=7, first=stat, missing_initial=0, missing_replay_n=0, stable_n=6)
        all_views = dict(eligible=10, with_truth=7, missing_truth=3, missing_initial=0, first=stat)
        self.assertEqual(check_denominators(coverage, effect, {"eligible": all_views}),
                         dict(visible=12, edit_eligible=10, no_target_question=3, comparable=7, pieces=7, stable=6,
                              truth_source="coverage-and-match"))
        with self.assertRaises(ValueError):
            check_denominators(coverage, effect, None)
        with self.assertRaises(ValueError):
            check_denominators(coverage, effect, {"eligible": dict(all_views, missing_truth=0)})
        with self.assertRaises(ValueError):
            check_denominators(coverage, dict(effect, missing_initial=1), {"eligible": all_views})

    def test_empty_denominator_is_not_zero_change(self):
        none = dict(n=3, planned=3, eligible=0, observed_all_questions=0)
        self.assertEqual(check_denominators(none, None, None)["comparable"], 0)
        no_gold = dict(none, eligible=2, observed_all_questions=2)
        result = check_denominators(no_gold, None, None)
        self.assertEqual((result["no_target_question"], result["comparable"], result["pieces"]), (2, 0, 0))
        self.assertEqual(result["truth_source"], "coverage-no-question-rows")
        accounting = dict(eligible=2, missing_truth=2, with_truth=0, missing_initial=0,
                          first={"n": 0, "pieces": 0})
        self.assertEqual(check_denominators(no_gold, None, {"eligible": accounting})["comparable"], 0)
        self.assertEqual(interval_status(None, -1), "no-interval")
        self.assertEqual(interval_status([-.2, -.2], -1), "degenerate")
        self.assertEqual(interval_status([-.2, 0], -1), "inconclusive")
        self.assertEqual(interval_status([-.2, -.1], -1), "supports")
        self.assertEqual(interval_status([.1, .2], -1), "opposes")
        self.assertEqual(joint_status(["supports"]*3+["inconclusive"]), "not-established")
        self.assertEqual(joint_status(["opposes"]*4), "opposes")

    def test_exact_scopes_and_duplicate_overall(self):
        row = dict(visibility="visible", area="all", selector="s0", divisor=8, comparison="defect-remove")
        self.assertEqual(indexed([row, dict(row, scope={"swaps": 3}), dict(row, kind="binary")]),
                         {("s0", 8): row})
        with self.assertRaises(ValueError):
            indexed([row, row.copy()])

    def test_background_needs_both_signs_on_the_shared_set(self):
        def term(sign, lo, hi):
            return dict(expected_sign=sign, effect=dict(correct_strict=dict(mean=(lo+hi)/2, ci95=[lo, hi])))
        members = {"background-reverse": term(-1, -.2, -.1), "background-remove": term(1, .2, .4)}
        first = dict(n=40, effects=members, expected_direction=dict(strict=dict(all_support=1, any_oppose=5)))
        r = dict(selector="s0", divisor=8, direction_family="background-fixed-remove-and-reverse",
                 visibility="visible", kind="type", area="all", first=first, stable=None, scope=None,
                 eligible=40, stable_n=40)
        calls = []
        out = SimpleNamespace(add=lambda _, result: calls.append(result))
        backgrounds(out, [r])
        self.assertEqual([v["family_result"] for v in calls], ["supports"]*2)
        members["background-reverse"] = term(-1, -.1, .2)
        backgrounds(out, [r])
        self.assertEqual(calls[-1]["family_result"], "not-established")

    def test_absent_background_intersection_is_explicit(self):
        actual = []
        info = {("s0", 8, "type", "background-fixed-remove-and-reverse"):
                {"null": (3, 3, 0), "a": (2, 2, 0), "b": (1, 1, 0)}}
        background_coverage(SimpleNamespace(add=lambda _, r: actual.append(r)), ("s0",), info)
        self.assertEqual(len(actual), 8)
        self.assertEqual(sum(x["status"] == "no-common-comparison" for x in actual), 7)
        present, = [x for x in actual if x["status"] == "no-stable-readouts"]
        self.assertEqual((present["n"], present["stable_n"]), (3, 0))
