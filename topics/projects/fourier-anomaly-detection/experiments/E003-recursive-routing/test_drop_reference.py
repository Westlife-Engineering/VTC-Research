"""D54 deterministic synthetic probes, no experiment inputs."""
import unittest

import numpy as np

import drop_reference as dr


def normal_data(n=5):
    rng = np.random.default_rng(54)
    taps = rng.random((3, n, n, 2304), dtype=np.float32)
    idx = np.arange(n)
    taps[:, idx, idx] = np.inf
    raw = rng.random((n, 4, 576), dtype=np.float32)
    raw[:, 1:] = taps.min(2).reshape(3, n, 576, 4).max(-1).transpose(1, 0, 2)
    return raw, taps


def readings():
    samples = [dict(role="calibration" if i >= 3 else "A", label=int(i == 0),
                    tiny=i == 0, group_id=str(i)) for i in range(23)]
    # Removing donor 0 raises the alarm threshold from 0 to 1. The tiny item
    # stays on the low branch with the identical score 1 and now ties the line.
    scores = np.zeros((2, 23))
    scores[0, :3] = [1, 1, 0]
    scores[1, :5] = [1, 0, 1, 2, 1]
    risk = np.full((4, 3, 23), dr.CUT - 1.)
    risk[1, 0, 1:5] = dr.CUT
    risk[3, 0, 1:5] = dr.CUT
    return samples, risk, scores


class DropReferenceTest(unittest.TestCase):
    def test_ties_and_moving_bottleneck(self):
        x = np.ones((4, 3, 576, 4), dtype=np.float32)
        x[:, 0, 0] = [.75, 1., .25, .25]
        x[0, 0, 0, 1] = .125
        x[0, 0, 0, 2] = .125
        full = np.zeros((4, 576), dtype=np.float32)
        full[1:] = x.min(0).max(-1)
        # Corner 0 is a tied bottleneck. Deleting image 0 moves it to corner 1.
        fields, counts = dr.remove(full, x, [0, 2], audit=True)
        self.assertEqual(full[1, 0], .75)
        self.assertEqual(fields[0, 1, 0], 1.)
        np.testing.assert_array_equal(fields[1], full)
        self.assertEqual(counts["peak_unique"].tolist(), [2, 0, 0, 0])
        self.assertEqual(counts["raised_peaks"].tolist(), [1, 0, 0, 0])
        self.assertGreater(counts["wins"].sum(), 6912)
        with self.assertRaises(AssertionError):
            dr.remove(full, x, [0, 2], omit=1)
        x[1] = np.inf
        dropped, _ = dr.remove(full, x, [0, 2], omit=1, audit=True)
        np.testing.assert_array_equal(dropped[1], full)
        x[2, 0, 5, 2] = np.nan
        with self.assertRaises(AssertionError):
            dr.remove(full, x, [0, 2], omit=1)

    def test_fits_and_all_four_cells(self):
        normal, taps = normal_data()
        (anchors, fits, stack), _, hashes = dr.train(normal, taps)
        for j in range(len(normal)):
            kept = [i for i in range(len(normal)) if i != j]
            reduced = normal.copy()
            for t in range(3):
                reduced[:, t+1] = taps[t][:, kept].min(1).reshape(len(normal), 576, 4).max(-1)
            np.testing.assert_array_equal(normal[j], reduced[j])
            self.assertEqual(dr.gate.sha_array(reduced), hashes[j])
            self.assertEqual(dr.ref.as_list(dr.ref.estimate(reduced)), dr.ref.as_list(fits[j]))
        rng = np.random.default_rng(19)
        for s in (rng.random((5, dr.maps.WIDTH), dtype=np.float32), np.zeros((5, dr.maps.WIDTH), np.float32)):
            full = dr.maps.expand(s)
            d = (1-s[:, 576:]).reshape(5, 3, 576, 4)
            fields, _ = dr.remove(full, d, dr.peaks_of(full, anchors["p"]), audit=True)
            values, rises = dr.crossed(full, fields, anchors["p"], fits, stack, audit=True)
            self.assertTrue(np.all(values[1] + dr.EPS >= values[0]))
            self.assertTrue(np.all(values[3] + dr.EPS >= values[2]))
            self.assertTrue(np.all(rises["second_rise"] >= -dr.EPS))
        np.testing.assert_array_equal(values[0], values[1])
        np.testing.assert_array_equal(values[2], values[3])
        np.testing.assert_array_equal(dr.peaks_of(full, anchors["p"]), [0, 1])

    def test_strict_alarm_and_threshold_only(self):
        samples, scores, actions = readings()
        rows = dr.outcomes(samples, scores, actions, np.ones(len(samples), bool))
        v = rows["tiny"]
        self.assertEqual(v["threshold"][1, 0], 1.)
        self.assertEqual(v["parent_threshold"], 0.)
        for name in ("lost", "unchanged_gate_flips", "unchanged_score_flips", "threshold_only", "ties"):
            self.assertEqual(v[name][1, 0], 1)
        self.assertEqual(v["fixed_flips"][1, 0], 0)
        v = rows["normal"]
        self.assertEqual(v["up"][1, 0], 2)
        self.assertEqual(v["near_cut"][1, 0], 2)
        self.assertEqual(v["rescued"][1, 0], 1)
        self.assertEqual(v["lost"][1, 0], 0)
        self.assertEqual(v["fixed_lost"][1, 0], 1)
        self.assertEqual(v["threshold_reversed"][1, 0], 1)
        self.assertEqual(rows["calibration"]["alarms"][1, 0], 1)
        self.assertEqual(dr.thresholds(np.ones((2, 19))).tolist(), [1., 1.])

    def test_sparse_groups_and_ranges(self):
        samples, scores, actions = readings()
        samples[0]["tiny"] = False
        use = {k: np.array([1, 0, 0]) for k in ("wins", "unique", "raised", "peak_unique", "peak_wins",
                                               "raised_peaks")}
        records = [(s, scores[:, :, i], actions[:, i], True, use) for i, s in enumerate(samples)]
        donors, effects = dr.summarize("sim/p", ["a", "b", "c"], records, use)
        self.assertTrue(all(r["flips"] is None for r in effects if r["size"] == "tiny"))
        rows = dr.ranges(effects)
        get = lambda s: next(r for r in rows if r["mode"] == "both" and r["product"] == "ALL" and r["size"] == s)
        self.assertEqual(get("A")["images"], 3)
        self.assertEqual(get("A")["zero_flips"], 2)
        self.assertEqual(get("A")["max_flips"], 2)
        self.assertIsNone(get("tiny")["max_flips"])
        check = next(r for r in dr.alignment(donors, effects) if r["size"] == "A" and r["mode"] == "search")
        self.assertEqual(check["wins_flips_overlap"], 1)

    def test_parent_provenance(self):
        normal, taps = normal_data()
        model, _, _ = dr.train(normal, taps)
        sim = np.zeros((5, dr.maps.WIDTH), dtype=np.float32)
        full = dr.maps.expand(sim)
        group = {}
        for a in (dr.bi.LOW, dr.bi.HIGH):
            r = dict.fromkeys(dr.bi.SOURCE, 0)
            r.update(arm=a, action=a, steps=192, visual_hash="vis", score=float(a == dr.bi.HIGH))
            group[a] = r
        gates = {b: dr.ref.emit(f"b6_{b}_bin", full[list(idx)], model[0][b], group)
                 for b, idx in dr.ref.bg.KEEP.items()}
        record = dict(key="x/p", n=5, support_index=None, visual="vis", maps=dr.gate.sha_array(full))
        args = dict(dataset="x", product="p"), group, gates, record, sim, model, True
        dr.query(*args)
        gates["p"]["score"] = 9.
        with self.assertRaises(AssertionError):
            dr.query(*args)


if __name__ == "__main__":
    unittest.main()
