"""G84 synthetic tests. No models, files of predictions or empirical fits."""
from copy import deepcopy
import json
import unittest

import numpy as np

import pin_gate as pg
from stage_pin_gate import contrasts
from test_alignment_gate import witnesses


class PinGate(unittest.TestCase):
    def test_gain_movement_and_shift_not_a_lower_bound(self):
        d = np.zeros((4, 576), np.float32)
        d[0, [4, 1]] = [1., .75]
        d[2, [4, 1, 292, 289]] = [.125, .25, 2., 1.75]
        for key, z in pg.measure(d).items():
            self.assertEqual(z["nominees"], [4, 1])
            self.assertEqual(z["shifted"], [292, 289])
            self.assertEqual(z["common"], 0)
            self.assertEqual(z["values"], dict(base=1.75, pin=2.125, shift=5.5, full=3.75, upper=5.5))
            cuts = {pg.arm(key, mode): {"cut": 3.} for mode in pg.MODES}
            cuts[pg.BASE[key]]["cut"] = 2.
            row = pg.geometry(z, key, cuts)
            self.assertEqual((row["boost"], row["move"]), (.375, 1.625))
            self.assertEqual(row["at_full_move_cross"], 1)
            self.assertEqual(row["at_base_boost_cross"], 1)
            # Refit the two-cell threshold to a tie exactly at the proposed score.
            cuts[pg.arm(key, "pin")]["cut"] = 2.125
            r = pg.decisions(z["values"], key, "pin", cuts)
            for k in ("full_fixed_down", "full_refit_up", "full_canceled", "equal", "high"):
                self.assertEqual(r[k], 1)

    def test_positions_can_change_without_score_loss(self):
        d = np.zeros((4, 576), np.float32)
        d[0, [15, 19, 20]] = 1.
        d[2, 0] = 1.
        for key, z in pg.measure(d).items():
            self.assertEqual(z["nominees"], [15, 19])
            self.assertEqual(z["final"], [0, 15])
            self.assertEqual(z["ties"]["base_edge_tie"], 1)
            self.assertEqual(z["ties"]["full_edge_tie"], 1)
            row = pg.geometry(z, key, {pg.FULL: {"cut": 2.}, pg.BASE[key]: {"cut": 3.}})
            self.assertEqual(row["moved_no_loss"], 1)
            self.assertEqual(row["hit1"], 1)
            self.assertEqual(row["at_full_pin_high"], 1)
            self.assertEqual(row["at_base_upper_low"], 0)  # equality remains high
            self.assertEqual(row["at_base_unresolved_low"], 1)

    def test_only_two_queries_and_independent_upper(self):
        d = np.zeros((4, 576), np.float32)
        for k in range(4):
            d[k, 2*k:2*k+2] = 1.
        a, b = (pg.measure(d)[k] for k in ("a", "b"))
        self.assertEqual(a["values"]["upper"], 8.)
        self.assertEqual(b["values"]["upper"], 4.)
        d[1:, 0:2] = .5
        x = pg.measure(d)["a"]
        self.assertEqual(x["values"]["pin"], 5.)
        d[1:, 120:122] = 2.
        y = pg.measure(d)["a"]
        self.assertEqual(y["values"]["pin"], 5.)
        self.assertGreater(y["values"]["full"], x["values"]["full"])
        self.assertEqual(y["values"]["shift"], x["values"]["shift"])
        with self.assertRaises(ValueError):
            pg.complete(2., d[1:])
        with self.assertRaises(ValueError):
            pg.nominate(d)
        with self.assertRaises(ValueError):
            pg.measure(d.astype(float))
        d[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pg.measure(d)

    def test_sparse_oracle_and_loo(self):
        rng = np.random.default_rng(84)
        for n in (12, 32):
            d = rng.random((n, 4, 576), dtype=np.float32)
            gates = pg.fit([pg.measure(r) for r in d])
            original = pg.tp.learn(d)
            for k, alias in ((pg.FULL, "all"), (pg.BASE["b"], "no16")):
                for field in ("median", "mad", "cut"):
                    self.assertEqual(gates[k][field], original[alias][field])
            self.assertEqual(set(gates), {pg.FULL, pg.BASE["b"], *pg.ARMS})
        sim = rng.uniform(-1, 1, (12, pg.maps.WIDTH)).astype(np.float32)
        observed = pg.measure(pg.maps.expand(sim))
        pg.check_sparse(sim, observed)
        wrong = deepcopy(observed)
        wrong["a"]["values"]["pin"] += .25
        with self.assertRaises(ValueError):
            pg.check_sparse(sim, wrong)
        with self.assertRaises(ValueError):
            pg.fit([observed]*12)

    def test_historical_witness_replay_and_tables(self):
        stats = pg.Diagnostics()
        for val in (0., 2.):
            rec, d, original, binary, affine, old, full_cut = witnesses(val)
            blocks = original, binary, affine, old
            z = pg.measure(d)
            gates = {name: dict(cut=1.) for name in pg.ARMS}
            gates[pg.FULL] = dict(cut=full_cut)
            gates[pg.BASE["b"]] = dict(cut=old[pg.BASE["b"]]["signals"]["cut"])
            pg.validate(rec, d, z, gates, blocks)
            stats.observe(rec, z, gates)
            replay = list(pg.derive(d, z, gates, original))
            self.assertEqual([r["arm"] for r in replay], pg.ARMS)
            for row in replay:
                action = pg.bi.HIGH if val else pg.bi.LOW
                self.assertEqual(row["action"], action)
                self.assertTrue(all(row[k] == original[action][k] for k in pg.bi.SOURCE))
                self.assertEqual(len(row["supplement_ids"]),
                                 0 if row["mode"] == "base" else len(pg.ADD[row["group"]]))
                json.dumps(row, allow_nan=False)
            for name in (pg.FULL, pg.BASE["b"]):
                for field in ("order", "signals", "maps_sha", "readout_arm"):
                    bad = deepcopy(blocks)
                    bad[-1][name][field] = "bad"
                    with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                        pg.validate(rec, d, z, gates, bad)
        rows = list(stats.geometry())
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["n"] == r["hit2"] == 2 for r in rows))
        routes = list(stats.dispatch())
        self.assertEqual(len(routes), 20)
        self.assertTrue(all(r["n"] == 2 and r["high"] == 1 for r in routes))

    def test_score_design(self):
        pairs, facts = contrasts()
        self.assertEqual(len(pg.ARMS), 7)
        self.assertTrue(set(pg.ARMS).isdisjoint(pg.tp.ARMS))
        self.assertEqual(len(facts), 2)
        self.assertEqual(len(pairs), len(set(pairs)))
        pg.paired.design(dict(arms=sorted({k for p in pairs for k in p}),
                              pairs=[list(p) for p in pairs], factorials=facts))
        for k in pg.BASE:
            for ref in ("P61-160510", "merger-only", "ag", "A192", "b6_p_bin",
                        pg.FULL, pg.BASE[k], pg.arm(k, "shift"), pg.arm(k, "upper")):
                self.assertIn((pg.arm(k, "pin"), ref), pairs)


if __name__ == "__main__":
    unittest.main()
