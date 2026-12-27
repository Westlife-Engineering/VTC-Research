"""CPU synthetic checks only. No registered experiment inputs."""
import itertools
import unittest

import numpy as np

import spread_stability as s
import test_drop_reference as fixtures


class SpreadTest(unittest.TestCase):
    def test_pairs_ties_and_batches(self):
        x = np.array([0., 0., 2., 6.])
        self.assertEqual(s.spread(x, False), 1.)
        self.assertEqual(s.spread(x, True), 3./np.sqrt(2.))
        self.assertEqual(s.cut(x, True), 1.+1.255*1.4826*(3./np.sqrt(2.)))
        batch = np.array([[x, -x], [2*x+2, np.ones_like(x)]])
        for pair in (True, False):
            results = s.cut(batch, pair)
            self.assertEqual(results.shape, (2, 2))
            for i, j in itertools.product(range(2), repeat=2):
                values = batch[i, j]
                center = np.median(values)
                if pair:
                    diffs = [abs(a-b) for a, b in itertools.combinations(values, 2)]
                    scale = np.median(diffs)/np.sqrt(2.)
                else:
                    scale = np.median(abs(values-center))
                self.assertEqual(results[i, j], center+1.255*1.4826*scale)
            self.assertEqual(results[1, 1], 1.)
            np.testing.assert_array_equal(results, s.cut(batch[..., ::-1], pair))
        for bad in (x[:1], x.astype(np.float32), np.array([np.inf, 1.]), np.array(0.)):
            with self.assertRaises(ValueError):
                s.cut(bad, True)
        with self.assertRaises(ValueError):
            s.cut(x, 1)

    def test_support_fields_and_witness(self):
        normal, taps = fixtures.normal_data(12)
        removed = np.broadcast_to(normal, (12, *normal.shape)).copy()
        for j in range(12):
            for t in range(3):
                nearest = np.delete(taps[t], j, axis=1).min(1)
                removed[j, :, t+1] = nearest.reshape(12, 576, 4).max(-1)
        model = s.train(normal, removed)
        (anchors, fits, stack), _, _ = s.dr.train(normal, taps)
        sim = np.random.default_rng(65).uniform(-1, 1, (12, s.dr.maps.WIDTH)).astype(np.float32)
        full = s.dr.maps.expand(sim)
        d = (1-sim[:, 576:]).reshape(12, 3, 576, 4)
        fields, _ = s.dr.remove(full, d, (0, 1))
        old, _ = s.dr.crossed(full, fields, anchors["p"], fits, stack)
        flags, values = s.decide(full, fields, model, old, audit=True)
        self.assertEqual(flags.shape, (2, 2, 25))
        self.assertTrue(np.all(flags[1, :, 1:13] <= flags[1, :, 13:]))
        report = s.ag.fit(normal)
        expected = s.ag.pools(full[None], report["ratio"])
        controls, group = {}, {}
        for action in (s.dr.bi.LOW, s.dr.bi.HIGH):
            x = dict.fromkeys(s.dr.bi.SOURCE, 0)
            x.update(arm=action, action=action, steps=192, readout_arm=action)
            group[action] = x
        for b, arm in enumerate(("r60_rpb", "r60_uen")):
            self.assertEqual(values[b], expected[arm][0])
            tau = report["arms"][arm]["cut"]
            high = bool(expected[arm][0] >= tau)
            action = s.dr.bi.HIGH if high else s.dr.bi.LOW
            row = s.dr.bi.copy_action(group[action], arm, high, action, dict(cut=tau, pool=values[b]))
            controls[arm] = dict(row, maps_sha="same")
        s.verify_parent(values, flags, model, group, controls, "same")
        controls["r60_uen"]["score"] = 3.
        with self.assertRaises(AssertionError):
            s.verify_parent(values, flags, model, group, controls, "same")
        cuts = list(s.cut_rows("sim/p", list(range(12)), model))
        self.assertEqual(len(list(s.products(cuts, "cuts"))), 4)
        for r in cuts:
            b = s.BACKGROUNDS.index(r["bg"])
            self.assertEqual(r["common_mad"], model["spread"][b, 0, 0])
            self.assertEqual(r["abs_shift_in_mad"], abs(r["cut"]-r["parent_cut"])/r["common_mad"])

    def test_matched_changes_from_distinct_parents(self):
        parents = np.zeros((2, 2, 1, 4), bool)
        parents[:, 1, 0, 0] = True
        after = parents.copy()
        after[:, 0, 0, [0, 2]] ^= True
        after[:, 1, 0, [1, 2]] ^= True
        data = s.overlap(parents, after, np.ones(4, bool))
        for k in ("parent_disagree", "mad_only", "pair_only", "both", "neither", "same_parent_pair_only"):
            self.assertTrue(np.all(data[k] == 1))
        self.assertTrue(np.all(data["same_parent_mad_only"] == 0))
        self.assertTrue(np.all(data["same_parent_both"] == 1))

    def test_recalibration_and_d54_effects(self):
        samples, original, actions = fixtures.readings()
        # The historical unit fixture has three donors. Fill the remaining
        # positions of a twelve-donor product with unchanged baseline routes.
        n = 12
        old = np.repeat(original[0:1, :1], 4, axis=0).repeat(n, axis=1)
        old[:, :original.shape[1]] = original
        flags = np.zeros((2, 2, 1 + 2*n, len(samples)), bool)
        flags[0, 0, 0] = old[0, 0] >= s.dr.CUT
        flags[0, 0, 1:n+1] = old[2] >= s.dr.CUT
        flags[0, 0, n+1:] = old[3] >= s.dr.CUT
        # The pair estimator has a different unmodified threshold; no removals affect it.
        flags[0, 1, :, 3:5] = True
        ids = [f"donor-{j}" for j in range(n)]
        effects, overlap = s.analyze("sim/p", ids, samples, flags, actions, np.ones(len(samples), bool))
        use = {k: np.zeros(n, int) for k in
               ("wins", "unique", "raised", "peak_unique", "peak_wins", "raised_peaks")}
        records = [(x, old[:, :, i], actions[:, i], True, use) for i, x in enumerate(samples)]
        _, before = s.dr.summarize("sim/p", ids, records, use)
        s.check_effects(effects, before)
        pick = lambda x: x["bg"] == "rpb" and x["condition"] == "Q1WN" and x["size"] == "tiny"
        rows = {x["scale"]: x for x in effects if pick(x) and x["donor"] == 0}
        self.assertEqual(rows["pair"]["parent_threshold"], 1.)
        self.assertEqual(rows["pair"]["flips"], 0)
        self.assertEqual(rows["mad"]["parent_threshold"], 0.)
        self.assertEqual(rows["mad"]["threshold_only"], 1)
        self.assertEqual(rows["mad"]["lost"], 1)
        paired = next(x for x in s.products(overlap, "overlap") if pick(x) and x["event"] == "alarm")
        self.assertEqual(paired["mad_only"], 1)
        self.assertEqual(paired["parent_disagree"], 1)
        self.assertEqual(paired["images"], 1)
        self.assertEqual(paired["donor_images"], n)
        self.assertTrue(all(x["flips"] is None for x in effects if x["size"] == "other"))


class ExportTest(unittest.TestCase):
    def test_different_columns(self):
        import tempfile,csv
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            s.output(Path(tmp),"products",[dict(kind="effects",flips=4),dict(kind="cuts",mean=1.5)])
            with (Path(tmp)/"products.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f)),[dict(kind="effects",flips="4",mean=""),
                                                         dict(kind="cuts",flips="",mean="1.5")])

if __name__ == "__main__":
    unittest.main()
