"""CPU tests for Z2 score-only analysis, no model, dataset or GPU needed."""
import unittest

import numpy as np

from e002 import inc_regrid_stats as r


class RegridStatsTest(unittest.TestCase):
    def setUp(self):
        self.g = np.tile(np.repeat(np.arange(18), 10), 2)
        self.batch = np.repeat([0, 1], 180)
        self.tiny = np.arange(360) % 2 == 0
        self.n = np.arange(360)//4 + 50*self.batch
        self.v = self.n + 6
        self.x = np.stack((self.v, self.n), axis=1)[:, :, None]

    def test_fixed_and_batch_strict_exclusion(self):
        # Same shift in both roles. Batch decisions stay the same, original thresholds do not.
        _, fixed, original = r.fit(self.x, self.x, self.g, self.batch)
        _, shifted, own = r.fit(self.x+11, self.x+11, self.g, self.batch)
        score, old, applied = r.fit(self.x+11, self.x, self.g, self.batch)
        np.testing.assert_array_equal(original, own)
        np.testing.assert_array_equal(old, fixed)
        np.testing.assert_array_equal(shifted, fixed+11)
        self.assertTrue((applied != own).any())
        for i, b in enumerate(self.batch):
            other = (self.batch == b) & (self.g != self.g[i])
            expected = np.sort(self.n[other])[[-18, -9]]
            np.testing.assert_array_equal(old[i], expected)
            np.testing.assert_array_equal(applied[i], score[i, :, None] > expected)
        self.assertTrue((score[:, :, None] == old[:, None, :]).any())
        with self.assertRaisesRegex(ValueError, "unbalanced batch"):
            r.fit(self.x[1:], self.x[1:], self.g[1:], self.batch[1:])

    def test_geometry_normalization_uses_original_when_fixed(self):
        x = np.concatenate([self.x, (self.x % 7)*3], axis=2)
        active = x + [5, 12]
        scores, gates, decisions = r.fit(active, x, self.g, self.batch)
        train = x[10:180, 1]
        mu, sd = train.mean(0), train.std(0)
        expected = ((active[0]-mu)/sd).sum(-1)
        gate = sorted(((train-mu)/sd).sum(-1), reverse=True)[17]
        np.testing.assert_allclose(scores[0], expected)
        np.testing.assert_allclose(gates[0, 0], gate)
        np.testing.assert_array_equal(decisions[0, :, 0], expected > gate)

    def test_tiny_refit_with_all_donors_and_missing_locations(self):
        rows = [dict(v=v, n=n, g_v=v, g_n=n, vote=i % 2 if i else "",
                     V_location=1 if i else "") for i, (v, n) in enumerate(zip(self.v, self.n))]
        w = r.stats.bootstrap(18, 12, 42)
        _, _, primary = r.fit(self.x, self.x, self.g, self.batch)
        rates = r.extra_rates(rows, primary[:, :, 0], self.g, self.batch, self.tiny, w)
        self.assertEqual(rates["V_vote"][1], 359)
        self.assertEqual(rates["batch_hit10_V_location"][1], 359)
        self.assertAlmostEqual(rates["V_vote"][0][0], 180/359)
        self.assertAlmostEqual(rates["batch_hit10_V_location"][0][0], primary[1:, 0, 0].mean())
        for t in r.TARGETS:
            y, size = rates["batch_tiny_hit"+str(t)]
            self.assertEqual(size, 180)
            for draw, counts in enumerate(w):
                ix = np.repeat(np.arange(len(self.g)), counts[self.g])
                alarms = []
                for i in ix[self.tiny[ix]]:
                    pool = ix[(self.g[ix] != self.g[i]) & (self.batch[ix] == self.batch[i])]
                    cut = sorted(self.n[pool], reverse=True)[len(pool)*t//100]
                    alarms.append(self.v[i] > cut)
                self.assertAlmostEqual(y[draw], np.mean(alarms))
        for draw, counts in enumerate(w):
            ix = np.repeat(np.arange(len(self.g)), counts[self.g])
            eligible = ix[ix != 0]
            correct = []
            for i in eligible:
                pool = ix[(self.g[ix] != self.g[i]) & (self.batch[ix] == self.batch[i])]
                cut = sorted(self.n[pool], reverse=True)[len(pool)*10//100]
                correct.append(self.v[i] > cut)
            for metric, x in (("vote", eligible % 2), ("V_location", np.ones(len(eligible)))):
                self.assertAlmostEqual(rates["batch_hit10_"+metric][0][draw], np.mean(correct*x))

    def test_decision_boundaries_and_counter_direction(self):
        for metric, limit in r.LIMITS.items():
            bad = limit + (.001 if metric == "batch_fp10" else -.001)
            x = dict(metric=metric, value=.8, contrast=limit, lo=min(limit, bad), hi=max(limit, bad))
            self.assertTrue(r.decision(x)["passed"])
            self.assertFalse(r.decision(x)["interval_passed"])
            self.assertFalse(r.decision(dict(x, contrast=bad))["passed"])

    def test_directions_and_masks(self):
        rows = [dict(support="R1", mode="c", arm="core12.pool-c", reference="core12.pool-b",
                     product="p", camera="C1", code="ZW", batch="B", bin="tiny",
                     hit=h, hit_ref=1-h, fp=0, fp_ref=1, vote=q, vote_ref=q)
                for h, q in ((1, None), (1, 0), (0, 1))]
        result = {z["axis"]: z for z in r.strata(rows)}
        z = result["all"]
        self.assertEqual((z["hit_added"], z["hit_lost"], z["fp_lost"]), (2, 1, 3))
        self.assertEqual((z["vote_n"], z["vote"]), (2, 1))
        self.assertNotIn("fp", result["bin"])

    def test_reference_dedup_and_cost_identity(self):
        p = dict(normal={"view_id": "n"}, visible={"view_id": "v"}, support={"R1": "r", "R2": "s"})
        rows = []
        for s in r.SUPPORTS:
            for m in r.GRIDS:
                n = 576 if m == "c" else 2304
                fields = dict(original_norm=1, mean_norm=.8, norm_ratio=.8, rms_ratio=.8,
                              relative_l2=.6, changed_rows=2304, patch=2304, block_rows=n,
                              blocks=32, merger=n, layer_inputs=n*32, h0_norm=1 if m == "a" else .8)
                for role in ("normal", "visible"):
                    rows.append(dict(pair_id="p", support=s, mode=m, arm=r.name(s, m), role=role,
                                     view_id=p[role]["view_id"], support_view=p["support"][s],
                                     **{k+tag: x for k in ("query_", "ref_") for tag, x in fields.items()}))
        out = r.costs(rows, {"p": p})
        self.assertEqual(len(out), 18)
        self.assertTrue(all(x["n"] == 1 for x in out))
        self.assertTrue(all(x["layer_inputs"] == 32*576 for x in out if x["mode"] == "c"))
        with self.assertRaisesRegex(ValueError, "incomplete costs"):
            r.costs(rows[:-1], {"p": p})
        rows[0]["ref_original_norm"] = .7
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            r.costs(rows, {"p": p})


if __name__ == "__main__":
    unittest.main()
