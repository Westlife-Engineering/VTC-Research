"""Regression tests for the E006 extension statistics."""

import unittest

import numpy as np

import statistics6
from extension.extra_stats import _familywise, analyze, calibrate
from test_stats6 import fixture, lookup, sample


class ExtensionStatisticsTests(unittest.TestCase):
    def test_original_arms_and_tables_match_with_full_bootstrap(self):
        cal, cal_scores, test, test_scores, arms = fixture()
        arms = arms[:-1]
        cal_scores, test_scores = cal_scores[:, :-1], test_scores[:, :-1]
        frozen = statistics6.calibrate("VisA", cal, cal_scores, arm_ids=arms)
        self.assertEqual(calibrate("VisA", cal, cal_scores, arms), frozen.cuts)
        original = statistics6.analyze(frozen, cal, cal_scores, test, test_scores)
        pairs = [(row["left"], row["right"]) for row in original["paired_intervals"]]
        extended = analyze("VisA", cal, cal_scores, test, test_scores, arms, frozen.cuts, pairs)
        self.assertEqual(extended["analysis"][0]["repetitions"], 2000)
        self.assertEqual(extended["analysis"][0]["seed"], 42)
        self.assertEqual(extended["by_product"] + extended["quality"], original["quality"])
        for name in original.keys() - {"quality"}:
            with self.subTest(table=name):
                self.assertEqual(extended[name], original[name])

    def test_arbitrary_arms_keep_st_an_gate_and_explicit_pairs(self):
        arms = ("candidate", "ST", "AP192", "tied-with-an", "AN")
        cal = [sample(f"cal-{i}", "cal") for i in range(20)]
        test = [sample(f"test-{i}", "test", label) for i, label in enumerate((0, 0, 1, 1))]
        cal_scores = np.zeros((len(cal), len(arms)), dtype=np.float64)
        test_scores = np.array([(0, 0, 0, 0, 0), (0, 0, 0, 0, 0),
                                (1, 0, 1, 1, 1), (1, 0, 1, 0, 0)], dtype=np.float64)
        cuts = calibrate("VisA", {s["id"]: s for s in cal}, cal_scores, arms)
        self.assertEqual(cuts, {"p": dict.fromkeys(arms, 0.)})
        pairs = [("candidate", "AN"), ("candidate", "AP192"), ("tied-with-an", "ST"),
                 ("candidate", "tied-with-an")]
        tables = analyze("VisA", cal, cal_scores, test, test_scores, arms, cuts, pairs)
        self.assertEqual([(r["left"], r["right"]) for r in tables["paired_intervals"]], pairs)
        self.assertEqual(lookup(tables["screening"], arm="candidate", omitted="ALL")["status"],
                         "pass")
        self.assertEqual(lookup(tables["screening"], arm="tied-with-an", omitted="ALL")["status"],
                         "st_only")
        self.assertEqual(tables["stability"], [])
        row = lookup(tables["transitions"], left="candidate", right="AN", subset="micro")
        self.assertEqual((row["rescued"], row["lost"], row["alarm_delta"]), (1, 0, 1))
        zero = lookup(tables["familywise_intervals"], left="candidate", right="AP192",
                      metric="micro_tp")
        self.assertEqual((zero["point"], zero["family_size"], zero["valid"]), (0., 3, 2000))

        reordered = analyze("VisA", cal[::-1], cal_scores[::-1], test[::-1], test_scores[::-1],
                            arms, cuts, pairs)
        self.assertEqual(tables, reordered)
        subset = analyze("VisA", cal, cal_scores[:, :1], test, test_scores[:, :1], arms[:1],
                         {"p": {"candidate": 0.}}, [])
        row = lookup(subset["screening"], arm="candidate", omitted="ALL")
        self.assertEqual(row["status"], "blocked")
        self.assertEqual(subset["familywise_intervals"], [])

    def test_cutoff_drift_split_overlap_and_bad_pair_are_rejected(self):
        cal, ca, test, te, arms = fixture()
        arms, ca, te = arms[:2], ca[:, :2], te[:, :2]
        cuts = calibrate("VisA", cal, ca, arms)
        with self.assertRaisesRegex(ValueError, "frozen cutoffs disagree"):
            analyze("VisA", cal, ca, test, te, arms, {**cuts, "p": {"ST": 1., "AN": 2.}}, [])
        overlap = [dict(test[0], group_id=cal[0]["group_id"]), *test[1:]]
        with self.assertRaisesRegex(ValueError, "share an ID or group"):
            analyze("VisA", cal, ca, overlap, te, arms, cuts, [])
        with self.assertRaisesRegex(ValueError, "duplicate contrast"):
            analyze("VisA", cal, ca, test, te, arms, cuts, [("ST", "AN"), ("ST", "AN")])
        with self.assertRaisesRegex(ValueError, "two distinct supplied arms"):
            analyze("VisA", cal, ca, test, te, arms, cuts, [("ST", "absent")])

    def test_family_radius_uses_max_centered_difference_and_complete_draws(self):
        arms = ("new", "ST", "AN", "AP192")
        pairs = [("new", "ST"), ("new", "AN")]
        estimates = dict(
            micro_tp=np.array([[5, 3, 4, 0], [5, 4, 1, 0], [5, 1, 3, 0], [5, 3, 4, 0]]),
            auroc=np.array([[.6, .4, .5, 0], [.6, .4, .4, 0],
                            [.8, .4, .6, 0], [.6, .4, np.nan, 0]]),
        )
        rows = list(_familywise("VisA", estimates, arms, pairs, has_micro=True))
        count = lookup(rows, left="new", right="ST", metric="micro_tp")
        self.assertEqual((count["point"], count["family_size"], count["valid"]), (2., 2, 3))
        self.assertAlmostEqual(count["radius"], 2.9)
        self.assertAlmostEqual(count["low"], -.9)
        self.assertAlmostEqual(count["high"], 4.9)
        rank = lookup(rows, left="new", right="AN", metric="auroc")
        self.assertEqual(rank["valid"], 2)
        self.assertAlmostEqual(rank["radius"], .195)
        rows = list(_familywise("VisA", estimates, arms, pairs, has_micro=False))
        empty = lookup(rows, left="new", right="ST", metric="micro_tp")
        self.assertEqual((empty["point"], empty["low"], empty["high"], empty["valid"]),
                         (None, None, None, 0))


if __name__ == "__main__":
    unittest.main()
