"""Synthetic checks only. No experiment data or real predictions."""
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from lt import negative_mix as nm


class NegativeMix(unittest.TestCase):
    def test_semantics_tie_and_greedy(self):
        q = dict(option_ids={"A":"No", "B":"Yes"}, letters=["A", "B"])
        p = dict(pred="B", option_order=["No", "Yes"], logits=[1, 1])
        self.assertEqual(nm.alarm_score(p, q), (1, 0))
        p["pred"] = "A"
        self.assertEqual(nm.alarm_score(p, q), (0, 0))
        p["logits"] = [3, -2]
        self.assertEqual(nm.alarm_score(p, q), (0, -5))
        for patch in (dict(pred="B"), dict(pred="X"), dict(option_order=["Yes", "No"]),
                      dict(logits=[np.nan, 0])):
            with self.assertRaises(ValueError):
                nm.alarm_score(dict(p, **patch), q)

    def test_alignment(self):
        row = dict(group_id="g", object_id="o", view_id="v", support_view_ids=["j"])
        p = dict(row, run_id="run", adapter="a", panel="a6_recheck", index=0, layout_id=0, route="global",
                 kq=64, kr=[16], kextra=0, field="vis", question_id="q", target=0,
                 prompt_sha256=hashlib.sha256(b"prompt").hexdigest(), option_order=["No", "Yes"])
        row["questions"] = dict(vis=dict(option_ids={"A":"No", "B":"Yes"}, letters=["A", "B"],
                                         target=0, question_id="q", prompt="prompt"))
        nm.aligned(row, p, "vis", 0, "run", "a")
        for patch in (dict(group_id="x"), dict(question_id="other"), dict(kr=[32]),
                      dict(route="div"), dict(target=1), dict(index=1), dict(support_view_ids=["other"])):
            with self.assertRaises(ValueError):
                nm.aligned(row, dict(p, **patch), "vis", 0, "run", "a")

    def test_composition_only_with_missing_state_and_repeat_draw(self):
        n = np.array([[4, 1, 2], [0, 3, 2]])
        sums = n*np.array([-1, 1, 0])
        d = nm.decompose(n, sums, np.array([[1, 1, 1], [0, 2, 1]]))
        self.assertAlmostEqual(d["gap"][0], 3/5+3/7)
        self.assertAlmostEqual(d["gap"][1], 6/8-2/4)
        np.testing.assert_allclose(d["composition"], d["gap"])
        np.testing.assert_allclose(d["within"], 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            nm.decompose(n, sums, np.array([[3, 0, 0]]))

    def test_disjoint_anchor_can_falsify_common_shift(self):
        n = np.array([[4, 1], [0, 3]])
        sums = n*np.array([-1, 1])
        reps = np.array([[1, 1], [1, 2]])
        for k in (-1, 0, 1):
            d = nm.decompose(n, sums, reps, np.array([-1, 1])*k)
            np.testing.assert_allclose(d["visible_composition"], k*d["gap"])
            np.testing.assert_allclose(d["visible_residual"], (1-k)*d["gap"])
        with self.assertRaisesRegex(ValueError, "anchor"):
            nm.decompose(n, sums, reps, np.array([np.nan, 0]))

    def test_entirely_within(self):
        n = np.array([[3, 1], [1, 3]])
        sums = np.array([[-1, -1], [1, 1]])
        d = nm.decompose(n, sums, np.array([[1, 1], [2, 0]]))
        np.testing.assert_allclose(d["composition"], 0)
        np.testing.assert_allclose(d["within"], [1, 4/3])
        np.testing.assert_allclose(d["gap"], d["within"])

    def test_rank_equal_cells_ties_and_repeated_cluster(self):
        x = [np.array([2]), np.array([0]), np.array([1])]
        y = [np.array([1]), np.array([1, 1]), np.array([1])]
        r = nm.rank(x, y, np.array([[1, 1, 1], [2, 1, 0]]))
        np.testing.assert_allclose(r["same"], [.5, 2/3])
        np.testing.assert_allclose(r["across"], [.5, .5])
        with self.assertRaisesRegex(ValueError, "empty"):
            nm.rank(x, y, np.array([[3, 0, 0]]))

    def test_opposite_count_changes_equal_product_scores(self):
        index = np.repeat(np.arange(18), 4)
        states = np.tile(["normal", "invisible", "invisible", "visible"], 18)
        states[index == 17] = ["normal"]*3+["visible"]
        before = np.array([states == "normal", np.where(states == "normal", 1, -1)], float)
        after = np.array([states == "invisible", np.where(states == "invisible", 1, -1)], float)
        rows = nm.analyze(states, index, np.arange(18), before, after)
        table = {(x["metric"], x["scope"], x["term"]):x for x in rows}
        self.assertEqual(table["flips", "single", "normal"]["down"], 3)
        self.assertEqual(table["flips", "both", "invisible"]["up"], 34)
        self.assertEqual(table["alarm", "equal", "gap"]["delta"], 2)
        self.assertEqual(table["score", "equal", "gap"]["delta"], 4)
        self.assertEqual(table["invisible_vs_normal", "equal", "same"]["delta"], 1)
        compare = [dict(arch="a", step=672, **x) for x in rows]
        ref = [dict(arch="a", metric="vis_alarm", contrast="matched_minus_random", policy="672",
                    subset=s, n=n, up=u, down=d, before=d/n, after=u/n, delta=z, lo=z, hi=z)
               for s, n, u, d, z in (("normal", 20, 0, 20, -1), ("invisible", 34, 34, 0, 1))]
        nm.verify_flips(compare, ref)
        bad = deepcopy(ref)
        bad[1]["lo"] = 0
        with self.assertRaisesRegex(ValueError, "parent"):
            nm.verify_flips(compare, bad)


if __name__ == "__main__":
    unittest.main()
