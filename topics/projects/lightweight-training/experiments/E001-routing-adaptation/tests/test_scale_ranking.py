import unittest

import numpy as np

from lt import scale_ranking as sr


class TestRanking(unittest.TestCase):
    def setUp(self):
        self.p = np.array([0, 0, 0, 1, 1, 2])
        self.y = np.array([True, False, False, True, False, True])
        self.z = np.array([2., 2., 0., 1., 2., 3.])
        self.reps = np.array([[1, 1, 1], [2, 1, 0], [1, 0, 2]])

    def test_multiplicities_and_missing_negatives(self):
        counts = sr.pair_counts(self.p, self.y, ~self.y, self.z)
        scores = sr.resampled(*counts, self.reps)
        observed = list(sr.observations("m512", "new", 576, "normal", *counts))
        self.assertEqual([(r["pairs"], r["wins"], r["ties"], r["losses"]) for r in observed],
                         [(3, 1, 1, 1), (6, 4, 1, 1), (9, 5, 2, 2)])
        np.testing.assert_allclose(scores["within"], [1.5/3, 3/5, 1.5/2])
        np.testing.assert_allclose(scores["within_squared"], [1.5/3, 6/9, 1.5/2])
        np.testing.assert_allclose(scores["within_macro"], [.375, .5, .75])
        for row, mult in enumerate(self.reps):
            indices = np.repeat(np.arange(len(self.p)), mult[self.p])
            y, z = self.y[indices], self.z[indices]
            self.assertEqual(scores["all"][row], sr.fc.auroc(y, z))
            pairs = [(.5 if z[i] == z[j] else float(z[i] > z[j]))
                     for i in np.flatnonzero(y) for j in np.flatnonzero(~y)
                     if self.p[indices[i]] != self.p[indices[j]]]
            self.assertAlmostEqual(scores["across"][row], np.mean(pairs))

    def test_product_shift_only(self):
        p = np.repeat(np.arange(3), 2)
        y = np.tile([True, False], 3)
        reps = np.vstack([np.ones(3), self.reps])
        scores = {}
        for m in sr.MODES:
            for t in sr.STEPS:
                z = y.astype(float)
                if m == "new" and t == 672:
                    z[p == 1] += 10
                scores[m, t] = sr.resampled(*sr.pair_counts(p, y, ~y, z), reps)
        effects = {(r["scope"], r["contrast"]):r for r in sr.comparisons("a", "both", scores)}
        for c in ("new_minus_camera", "new_minus_replay", "camera_minus_replay"):
            for field in ("step576", "step672", "change", "change_lo", "change_hi"):
                self.assertEqual(0, effects["within", c][field])
        self.assertAlmostEqual(-2/6, effects["across", "new_minus_camera"]["change"])
        self.assertAlmostEqual(-2/9, effects["all", "new_minus_camera"]["step672"])
        self.assertEqual(0, effects["across", "camera_minus_replay"]["change_hi"])

    def test_full_panel_and_nonparallel_change(self):
        rows = [dict(group_id=i, object_id=i, view_id=i, category=i//24,
                     visibility=("visible", "visible", "normal", "invisible")[i % 4])
                for i in range(576)]
        z = np.array([r["visibility"] == "visible" for r in rows], float)
        data = {(a, m, t):dict(vis_score=z*(int(m == "new") - int(t == 576 and m == "camera")))
                for a in sr.sc.NETS for m in sr.MODES for t in sr.STEPS}
        obs, effects = sr.analyze(data, rows, 10)
        self.assertEqual(len(obs), 108)
        self.assertEqual(len(effects), 216)
        for row in effects:
            if row["scope"] == "across_minus_within":
                self.assertEqual(row["change"], 0)
            elif row["contrast"] == "new_minus_camera":
                self.assertEqual((row["step576"], row["step672"], row["change"]), (1, .5, -.5))
                self.assertEqual((row["change_lo"], row["change_hi"]), (-.5, -.5))
        rows[3]["group_id"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate group_id"):
            sr.analyze(data, rows, 10)

    def test_reject_corruption_and_empty_draw(self):
        for bad in (self.z[:-1], self.z * np.nan):
            with self.assertRaises(ValueError):
                sr.pair_counts(self.p, self.y, ~self.y, bad)
        with self.assertRaises(ValueError):
            sr.pair_counts(self.p, self.y, self.y, self.z)
        counts = sr.pair_counts(self.p, self.y, ~self.y, self.z)
        with self.assertRaisesRegex(ValueError, "empty product draw"):
            sr.resampled(*counts, np.array([[0, 0, 3]]))
