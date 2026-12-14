"""Small synthetic checks of grouped resampling and E005 metrics."""

import unittest

import numpy as np

from evaluate import calibrate, summarize
from intervals import groups_for, multiplicities, paired, weighted_cutoffs


def row(group, label, category="pcb"):
    return dict(group_id=group, gold=int(label > 0), micro=label == 1, category=category)


class IntervalTests(unittest.TestCase):
    def test_groups_follow_mixed_label_signature(self):
        rows = [row("a", 0), row("a", 1), row("b", 0), row("b", 1), row("c", 0)]
        draws = multiplicities(groups_for(rows), np.random.default_rng(42), 32)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        np.testing.assert_array_equal(draws[:, 2], draws[:, 3])
        np.testing.assert_array_equal(draws[:, 0] + draws[:, 2], 2)
        np.testing.assert_array_equal(draws[:, 4], 1)

    def test_weighted_order_statistic_recalculates_cutoff(self):
        scores = np.arange(20, dtype=float)
        weights = np.ones((3, 20), dtype=np.int32)
        weights[1, 0] = 0
        weights[1, -1] = 2
        weights[2, 0] = 2
        weights[2, -1] = 0
        np.testing.assert_array_equal(weighted_cutoffs(scores, weights), [18, 19, 17])

    def test_point_metrics_match_primary_scorer_and_intervals_are_paired(self):
        cal = {f"cal{i}": row("c" + str(i), 0) for i in range(20)}
        ca = {sid: {"ST": float(i), "DY": float(i), "V": float(i)}
              for i, sid in enumerate(cal)}
        test = {"normal1": row("n1", 0), "normal2": row("n2", 0),
                "tiny": row("t1", 1), "other": row("t2", 2)}
        te = {
            "normal1": {"ST": 19., "DY": 20., "V": 20.},
            "normal2": {"ST": 17., "DY": 18., "V": 18.},
            "tiny": {"ST": 18., "DY": 21., "V": 21.},
            "other": {"ST": 20., "DY": 18., "V": 18.},
        }
        for scores in (ca, te):
            for r in scores.values():
                r["A_max"] = float(r["ST"] >= 19)
        cuts = calibrate(cal, ca)
        result = paired(cal, ca, test, te, cuts, reps=192)
        reference = summarize(test, te, cuts)["metrics"]
        for m, named in result["points"].items():
            for name, val in named.items():
                self.assertAlmostEqual(val, reference[m][name])
        self.assertEqual(result["comparisons"]["ST"]["micro_recall"]["difference"], 1)
        self.assertEqual(result["comparisons"]["A_max"]["micro_recall"]["difference"], 1)
        self.assertEqual(result["comparisons"]["ST"]["fpr"]["difference"], 0)
        self.assertEqual(result["comparisons"]["ST"]["recall"]["difference"], 0)
        self.assertEqual(result["comparisons"]["V"]["micro_recall"]["interval_95"], [0, 0])
        self.assertEqual(result["comparisons"]["V"]["micro_recall"]["valid_repetitions"], 192)
        self.assertEqual(result, paired(cal, ca, test, te, cuts, reps=192))

    def test_group_overlap_is_an_error(self):
        cal = {"cal": row("same", 0)}
        test = {"test": row("same", 0)}
        with self.assertRaisesRegex(ValueError, "overlap"):
            paired(cal, {}, test, {}, {}, reps=1)


if __name__ == "__main__":
    unittest.main()
