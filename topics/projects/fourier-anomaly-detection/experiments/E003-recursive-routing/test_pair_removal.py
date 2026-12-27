"""Synthetic D58 checks. No registered runs, inputs, devices or timing calls."""
import unittest

import numpy as np

import pair_removal as p


def support(n):
    rng = np.random.default_rng(58)
    x = rng.random((3, n, n, 2304), dtype=np.float32)
    i = np.arange(n)
    x[:, i, i] = np.inf
    base = rng.random((n, 4, 576), dtype=np.float32)
    base[:, 1:] = x.min(2).reshape(3, n, 576, 4).max(-1).transpose(1, 0, 2)
    return base, x


def example():
    records = [dict(group_id=str(i), role="A" if i < 3 else "calibration",
                    label=int(i == 0), tiny=i == 0) for i in range(23)]
    actions = np.zeros((2, 23))
    actions[0, :3] = [1., 1., -1.]
    actions[1, :5] = [1., 0., -1., 2., 1.]
    one = np.zeros((4, 4, 23))
    two = np.zeros((2, 6, 23))
    one[3, 2, 1] = p.dr.CUT
    # 0 and 1 are silent singly. The pair moves two calibration images, enough
    # to raise the cutoff by one and flip two unchanged A readouts.
    two[:, 0, 3:5] = p.dr.CUT
    return records, one, actions, two, np.ones(23, dtype=bool)


class PairRemovalTest(unittest.TestCase):
    def test_ties_third_distance_and_stability(self):
        n = 5
        d = np.ones((n, 3, 576, 4), np.float32)
        d[:, 0, 0] = [.5, .5, .25, .5]
        # Two tied nearest donors at corner 2; the bottleneck moves from
        # corner 0/1/3 to corner 2 only if that particular pair is removed.
        d[:, 0, 0, 2] = [.125, .125, .875, 1., 1.]
        d[:, 1, 0, 3] = [.1, .2, .3, .4, .5]
        d[:, 2, 1, :] = .25
        full = np.zeros((4, 576), dtype=np.float32)
        full[1:] = d.min(0).max(-1)
        before = d.copy()
        x = np.concatenate([v for _, v in p.pair_blocks(full, d, audit=True, block=3)])
        y = np.concatenate([v for _, v in p.pair_blocks(full, d, block=1)])
        self.assertEqual(x[0, 1, 0], .875)
        self.assertTrue(np.all(x[1:, 1, 0] == .5))
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(d, before)
        with self.assertRaises(AssertionError):
            list(p.pair_blocks(full, d, omit=0))

    def test_every_pair_and_support_omission(self):
        n = 6
        normal, taps = support(n)
        fits, report = p.train(normal, taps)
        self.assertEqual(report["count"], 15)
        for i, (a, b) in enumerate(p.pairs(n)):
            ids = [k for k in range(n) if k not in {a, b}]
            exact = normal.copy()
            for j in range(3):
                exact[:, j+1] = taps[j][:, ids].min(1).reshape(n, 576, 4).max(-1)
            self.assertEqual(p.dr.ref.as_list(fits[0][i]), p.dr.ref.as_list(p.dr.ref.estimate(exact)))
        taps[1, 1, 1] = 0.
        with self.assertRaises(AssertionError):
            p.train(normal, taps)

    def test_fixed_and_refitted_against_slice(self):
        n = 5
        normal, taps = support(n)
        (anchors, fitted, stack), _, _ = p.dr.train(normal, taps)
        pair_model, _ = p.train(normal, taps)
        sim = np.random.default_rng(581).uniform(-1, 1, (n, p.dr.maps.WIDTH)).astype(np.float32)
        x = p.dr.maps.expand(sim)
        d = (1-sim[:, 576:]).reshape(n, 3, 576, 4)
        singles, _ = p.dr.remove(x, d, (0, 1))
        one, _ = p.dr.crossed(x, singles, anchors["p"], fitted, stack)
        risks = p.query(sim, anchors["p"], pair_model, one, audit=True)
        for j, (a, b) in enumerate(p.pairs(n)):
            keep = [k for k in range(n) if k != a and k != b]
            expected = p.dr.maps.middle_only(sim, keep)
            for mode, model in enumerate((pair_model[0][j], anchors["p"])):
                self.assertEqual(risks[mode, j], p.dr.ref.route(expected, model)[2]["PKB0131"])
            self.assertGreaterEqual(risks[1, j] + p.dr.EPS, max(one[1, a], one[1, b]))

    def test_silence_is_not_query_synergy(self):
        base = np.zeros(3, bool)
        singles = np.zeros((4, 3), bool)
        singles[0, 0] = singles[1, 0] = True
        pairs = np.zeros((6, 3), bool)
        pairs[0, 1] = True
        v, extra = p.transitions(base, singles, pairs, np.ones_like(base))
        self.assertEqual(v["left"][0], 1)
        self.assertEqual(v["right"][0], 1)
        self.assertEqual(v["synergy"][0], 1)
        self.assertEqual(v["cancelled"][0], 1)
        self.assertEqual(v["both_back"][0], 1)
        self.assertTrue(extra[0, 1])

    def test_combined_calibration_and_missing_strata(self):
        groups = p.analyze(*example())
        values = groups["A"]["values"]
        self.assertEqual(values["threshold"][0], 1.)
        self.assertEqual(values["gate_changed"][0], 0)
        self.assertEqual(values["alarm_synergy"][0], 2)
        self.assertEqual(values["alarm_synergy_rescued"][0], 1)
        self.assertEqual(values["alarm_synergy_lost"][0], 1)
        self.assertEqual(values["threshold_only"][0], 2)
        self.assertEqual(values["unchanged_gate_flips"][0], 2)
        self.assertEqual(values["fixed_changed"][0], 0)
        self.assertEqual(values["alarm_cancelled"][1], 1)
        self.assertEqual(groups["combined"]["values"]["gate_synergy"][0], 2)
        items = list(p.pair_rows("x/test", 4, groups))
        self.assertEqual(len(items), 42)
        self.assertTrue(all(v["alarm_changed"] is None for v in items if v["size"] == "other"))
        table = list(p.summarize("x/test", 4, groups))
        total = list(p.aggregate(table))
        find = lambda s, event: next(x for x in total if x["dataset"] == "ALL" and
                                      x["size"] == s and x["event"] == event)
        self.assertEqual(find("A", "alarm")["images"], 3)
        self.assertEqual(find("A", "gate")["zero_then_changed"], 0)
        self.assertEqual(find("combined", "gate")["zero_then_changed"], 1)
        self.assertEqual(find("A", "alarm")["zero_then_changed"], 1)
        self.assertEqual(find("A", "alarm")["both_single_zero"], 3)
        self.assertIsNone(find("other", "gate")["pair_zero"])


if __name__ == "__main__":
    unittest.main()
