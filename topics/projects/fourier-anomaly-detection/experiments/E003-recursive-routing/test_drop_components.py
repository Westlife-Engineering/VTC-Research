"""Synthetic checks for D61. No experiment inputs or devices."""
import unittest

import numpy as np

import drop_components as dc
import test_drop_reference as fixtures


def data():
    normal, taps = fixtures.normal_data(6)
    (anchors, fits, stack), _, _ = dc.dr.train(normal, taps)
    dropped = np.broadcast_to(normal, (6, *normal.shape)).copy()
    for i in range(6):
        for j in range(3):
            block = np.delete(taps[j], i, axis=1)
            dropped[i, :, j+1] = block.min(1).reshape(6, 576, 4).max(-1)
    return normal, dropped, anchors["p"], fits, stack


class DropComponentsTest(unittest.TestCase):
    def test_peak_weights_and_intercept(self):
        maps = np.zeros((4, 576), np.float32)
        maps[0, 0] = 2
        maps[1, 1] = .5
        weights = np.array([1., 2., 3., 4.])
        expected = 5*2 + 11 + 3/576
        self.assertAlmostEqual(dc.pooled(maps, weights), expected)
        maps[1, 1] = 1
        self.assertAlmostEqual(dc.pooled(maps, weights), 32 + 4/576)
        offset = np.array([1., .5, .25, 0])
        shifted = dc.pooled(maps+offset[:, None], weights)
        self.assertAlmostEqual(shifted-dc.pooled(maps, weights), 17*(weights @ offset))

    def test_floor_and_retained_query(self):
        normal, removed, anchor, _, stack = data()
        original = stack["layers"][1].copy()
        stack["layers"][1][0, 2, 0] = dc.FLOOR
        with self.assertRaises(AssertionError):
            dc.train(normal, removed, anchor, stack)
        stack["layers"][1][:] = original
        stack["PKB0131"][1][0] = dc.FLOOR
        with self.assertRaises(AssertionError):
            dc.train(normal, removed, anchor, stack)
        removed[0, 0, 1, 1] += 1.
        with self.assertRaises(AssertionError):
            dc.train(normal, removed, anchor, stack)

    def test_true_and_counterfactual_thresholds(self):
        normal, removed, anchor, fitted, stack = data()
        model = dc.train(normal, removed, anchor, stack)
        rng = np.random.default_rng(61)
        x = rng.random((4, 576), dtype=np.float32)
        y = x + rng.random((6, 4, 576), dtype=np.float32)
        y[:, 0] = x[0]
        old, _ = dc.dr.crossed(x, y, anchor, fitted, stack, audit=True)
        flags, err, _ = dc.decide(x, y, model, old)
        self.assertLess(err, 1e-9)
        np.testing.assert_array_equal(flags[dc.D54], old >= dc.dr.CUT)
        for i in range(6):
            for w, reference in enumerate((anchor, fitted[i])):
                scale = reference["layers"][1].ravel()
                expected_w = scale[0]/scale
                np.testing.assert_array_equal(model["weights"][w, i], expected_w)
                def direct(example):
                    field = np.sum(example.astype(float)*expected_w[:, None], axis=0)
                    ordered = sorted(field)
                    return 5*ordered[-1]+11*ordered[-2]+np.mean(field)
                by_source = []
                for source in (normal, removed[i]):
                    score = np.array([direct(z) for z in source])
                    center = np.median(score)
                    by_source.append((center, np.median(abs(score-center))))
                for idx, (c, m) in enumerate(((0, 0), (1, 1), (1, 0), (0, 1))):
                    threshold = by_source[c][0]+dc.K*by_source[m][1]
                    self.assertAlmostEqual(model["tau"][w, idx, i], threshold)
                    for q, field in enumerate((x, y[i])):
                        a = dc.CASES.index((q, w, dc.NAMES[idx]))
                        self.assertEqual(flags[a, i], direct(field) >= threshold)
        old[2, 1] += 1.
        with self.assertRaises(AssertionError):
            dc.decide(x, y, model, old)

    def test_disjoint_patterns(self):
        flags = np.arange(8)
        x = (flags & 4) != 0
        y = (flags & 2) != 0
        joint = (flags & 1) != 0
        table = dc.classify_changes(np.zeros(8, bool), x, y, joint)
        self.assertTrue(all(v.sum() == 1 for v in table.values()))
        self.assertTrue(table["joint_only"][1])
        self.assertTrue(table["cancel_both"][6])
        self.assertTrue(table["either"][7])
        self.assertTrue(np.all(np.stack(list(table.values())).sum(0) == 1))

    def test_d54_alarms_and_empty_groups(self):
        samples, old, actions = fixtures.readings()
        ids = ["a", "b", "c"]
        flags = np.zeros((len(dc.CASES), 3, len(samples)), bool)
        flags[dc.D54] = old >= dc.dr.CUT
        different = np.ones(len(samples), bool)
        effects, interactions = dc.analyze("sim/p", ids, samples, flags, actions, old, different)
        use = {k: np.zeros(3, int) for k in
               ("wins", "unique", "raised", "peak_unique", "peak_wins", "raised_peaks")}
        records = [(s, old[:, :, i], actions[:, i], True, use) for i, s in enumerate(samples)]
        _, before = dc.dr.summarize("sim/p", ids, records, use)
        dc.check_effects(effects, before)
        self.assertEqual(len(effects), 7*3*16)
        self.assertEqual(len(interactions), 7*3*6*3)
        check = next(v for v in effects if v["mode"] == "q1w1n1" and
                     v["size"] == "tiny" and v["donor"] == 0)
        self.assertEqual(check["unchanged_gate_flips"], 1)
        table = list(dc.summarize(effects, "effects"))
        row = next(v for v in table if v["product"] == "ALL" and v["mode"] == "q1w1n1" and v["size"] == "A")
        self.assertEqual((row["images"], row["donor_images"]), (3, 9))
        self.assertTrue(all(v["changed"] is None for v in table if v["size"] == "other"))


if __name__ == "__main__":
    unittest.main()
