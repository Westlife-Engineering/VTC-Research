"""C5 synthetic data only. No run directory or model access."""
from itertools import product
import unittest

import numpy as np

from e002 import inc_recipient_calibration as c
from e002 import inc_recipient_stats as original


class Calibration(unittest.TestCase):
    def test_refit_matches_explicit_resampling(self):
        rng = np.random.default_rng(8)
        g = np.tile(np.repeat(np.arange(4), [3, 4, 5, 6]), 2)
        batch = np.repeat(["one", "two"], 18)
        scores = rng.integers(-5, 6, size=(36, 2)) + (batch == "two")[:, None]*40
        common = np.column_stack((scores[:, 1], scores[:, 1]+rng.integers(-1, 2, size=len(g))))
        weights = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [3, 0, 0, 1], [0, 0, 2, 2]])
        for train in (common, scores[:, 1:]):
            pts, totals, folds = c.refit(scores, train, g, batch, weights)
            for row in folds:
                self.assertEqual(row["train_n"], (18-row["held"])*train.shape[1])
                self.assertLessEqual(row["train_fp"], row["allowed"])
            for t in c.TARGETS:
                for j, w in enumerate(weights):
                    flags = []
                    for i, score in enumerate(scores):
                        mask = (batch == batch[i]) & (g != g[i])
                        values = np.repeat(train[mask], w[g[mask]], axis=0).ravel()
                        cut = sorted(values, reverse=True)[len(values)*t//100]
                        flags.append(score > cut)
                    if j == 0:
                        np.testing.assert_array_equal(pts[t], flags)
                    np.testing.assert_array_equal(totals[t][j], w[g] @ np.array(flags, dtype=int))

    def test_tie_and_common_double_count(self):
        g = np.repeat([0, 1], 5)
        w = np.ones((1, 2), dtype=int)
        test = np.tile([9, 8], (10, 1))
        normals = np.tile([8, 0], (10, 1))
        normals[0, 0] = normals[5, 0] = 9
        pts, _, folds = c.refit(test, normals, g, np.ones(10), w)
        self.assertTrue(all(r["train_n"] == 10 for r in folds))
        np.testing.assert_array_equal(pts[10], np.tile([1, 0], (10, 1)))
        self.assertEqual(pts[5].sum(), 0)

    def test_missing_product_in_batch(self):
        with self.assertRaisesRegex(ValueError, "every product"):
            c.refit(np.ones((2, 2)), np.ones((2, 1)), np.arange(2), np.arange(2), np.ones((1, 2)))

    def test_camera_pooling(self):
        # Camera A has four comparisons, B has one tie. Cross-camera comparisons excluded.
        within, camera = c.auc(np.array([[1, 0], [2, 0], [3, 3]]), np.array(["a", "a", "b"]))
        self.assertAlmostEqual(camera, 4.5/5)
        self.assertAlmostEqual(within, 6.5/9)

    @staticmethod
    def cohort():
        rng = np.random.default_rng(1)
        pairs, data = {}, {}
        for i in range(24):
            pid = str(i)
            pairs[pid] = dict(product=str(i % 3), batch=str(i//12), camera=str(i % 2),
                              code="AK", bin="tiny", n_t=1, n_u=544)
            for m, s, r, a in product(c.MODELS, c.SUPPORTS, c.REGIONS, original.ARMS):
                v, n = rng.integers(-4, 5, size=2)
                data[pid, m, s, r, a] = (v, n, int(v > 1), int(n > 0), 0, int(n == 0), 0, 0, 0, 0)
        return pairs, data

    def test_replay_and_rule_interactions(self):
        pairs, data = self.cohort()
        tabs = c.summarize(pairs, data, draws=21)
        prior = original.summarize(pairs, data, draws=21)["main"]
        self.assertEqual(c.replay(tabs["main"], prior), 2*8*3*(5+5+4))
        rows = {(r["model"], r["rule"]): r["value"] for r in tabs["main"]
                if r["support"] == "R1" and r["contrast"] == "b-x" and r["term"] == "E" and r["metric"] == "sep"}
        for m in (*c.MODELS, "ad-qwen"):
            self.assertAlmostEqual(rows[m, "common10-endpoint10"],
                                   rows[m, "common10"]-rows[m, "endpoint10"])
        self.assertAlmostEqual(rows["ad-qwen", "raw-common10"],
                               rows["ad", "raw-common10"]-rows["qwen", "raw-common10"])
        self.assertTrue(all(r["after"]-r["before"] == r["added"]-r["lost"] for r in tabs["changes"]))
        self.assertEqual(len(tabs["examples"]), 24*4*2*2*2)
        for r in tabs["examples"]:
            self.assertEqual(r["raw_N_correct"], 1-r["N_invalid"]-r["N_yes"])
        old = [r for r in prior if r["stratum"] == "all" and r["contrast"] == "r-b"]
        old[0]["value"] += 1
        with self.assertRaisesRegex(ValueError, "C1 replay"):
            c.replay(tabs["main"], prior)


if __name__ == "__main__":
    unittest.main()
