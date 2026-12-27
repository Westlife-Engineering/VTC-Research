"""G90 synthetic checks. CPU arrays and in-memory action witnesses only."""
from copy import deepcopy
from fractions import Fraction
import json
import math
import unittest

import numpy as np

import quota_gate as q
from stage_quota_gate import contrasts
from test_alignment_gate import witnesses


def fixture():
    # h_b=1, h_p=2, relative t_b=1/2, t_p=3/4.
    return q.fit(dict(b=[1, 2, 4, 6], p=[1, 4, 8, 10]), dict(b=5., p=7.))


def book(gates):
    return {"mock/widget": dict(n=4, gates=gates)}


class Quota(unittest.TestCase):
    def test_interior(self):
        gates = fixture()
        self.assertEqual([gates[k]["requested"] for k in q.MID], [1, 2, 1, 2])
        self.assertEqual([gates[k]["cut"] for k in q.MID], [5., 3., 9., 6.])
        self.assertEqual([gates[k]["cut"] for k in q.REL], [3.5, 9.])
        self.assertEqual(gates[q.REL[0]]["relative"], .75)
        self.assertEqual(q.plan(book(gates))[0], q.MID+q.REL)
        json.dumps(gates, allow_nan=False)
        # Source equality must stay H. A lower endpoint one ULP below the upper is excluded.
        b = [0., 1., 2., 3.]
        same = q.fit(dict(b=b, p=b), dict(b=1., p=3.))
        self.assertEqual([same[k]["cut"] for k in q.REL], [3., 1.])
        hi = math.nextafter(1., math.inf)
        self.assertEqual(q.threshold(1., hi, Fraction(1, 2)), hi)

    def test_ties(self):
        gates = q.fit(dict(b=[1, 2, 2, 6], p=[1, 4, 8, 10]), dict(b=5., p=7.))
        bp = q.MID[1]
        low, high = gates[bp], gates[bp+"_hi"]
        self.assertTrue(low["tied"] and high["tied"])
        self.assertEqual((low["realized"], low["cut"]), (1, 4.))
        self.assertEqual((high["realized"], high["cut"]), (3, 1.5))
        self.assertIsNone(gates[q.REL[0]]["cut"])
        self.assertEqual(gates[q.REL[0]]["missing"], "tie")
        combined = {**book(gates), "mock/clear": dict(n=4, gates=fixture())}
        arms, missing = q.plan(combined)
        self.assertEqual(arms, q.MID + [bp+"_hi", q.REL[1]])
        self.assertEqual(missing, {q.REL[0]: ["mock/widget"], q.REL[1]: []})
        self.assertEqual(set(contrasts(arms)[1]), {"score_quota_mid", "score_quota_mid_hi"})
        report = list(q.quota_rows(combined, arms))
        self.assertEqual(len(report), 14)
        self.assertEqual(sum(v["scored"] for v in report), 12)
        self.assertEqual(sum(v["missing"] == "tie" for v in report), 1)

    def test_extremes_and_bad_support(self):
        scores = dict(b=[2., 2.], p=[4., 5.])
        zero_all = q.fit(scores, dict(b=3., p=4.))
        self.assertEqual(q.plan(book(zero_all))[0], q.MID)
        self.assertEqual(zero_all[q.MID[2]]["cut"], math.nextafter(5., math.inf))
        self.assertEqual(zero_all[q.MID[1]]["cut"], 2.)
        self.assertEqual([zero_all[k]["missing"] for k in q.REL], ["extreme"]*2)
        split = q.fit(scores, dict(b=3., p=5.))
        self.assertEqual([split[q.MID[1]+suffix]["realized"] for suffix in ("", "_hi")], [0, 2])
        json.dumps(split, allow_nan=False)
        for bad in (dict(b=[], p=[]), dict(b=[1], p=[1, 2]), dict(b=[1], p=[np.nan])):
            with self.assertRaises(ValueError):
                q.fit(bad, dict(b=1., p=1.))
        with self.assertRaises(ValueError):
            q.fit(scores, dict(b=math.inf, p=1.))

    def test_no_query_tuning_and_loo(self):
        rng = np.random.default_rng(90)
        for n in (12, 32):
            d = rng.random((n, 4, 576), dtype=np.float32)
            z = [q.pg.measure(v) for v in d]
            old = q.pg.fit(z)
            scores = {x: [q.scores(v)[x] for v in z] for x in q.MODE}
            cuts = {x: old[k]["cut"] for x, k in q.OLD.items()}
            gates = q.fit(scores, cuts)
            backup = deepcopy(gates)
            arms, _ = q.plan(book(gates))
            for a in arms:
                spec = gates[a]
                base = np.asarray(scores[spec["score_axis"]])
                ref = np.asarray(scores[spec["quota_axis"]])
                self.assertEqual(sum(base >= spec["cut"]), spec["realized"])
                self.assertEqual(sum(ref >= spec["source_cut"]), spec["requested"])
            stats = q.Diagnostics(arms)
            for values in z:
                stats.observe(dict(dataset="mock", product="widget", role="support"), values, gates, old)
            for record in stats.table():
                self.assertEqual(record["at_quota_up"], record["at_quota_down"])
                self.assertEqual(record["n"], n)
            self.assertEqual(backup, gates)

    def test_witness_and_replay(self):
        gates = fixture()
        for val in (0., 2.):
            item, d, original, binary, affine, old, cut = witnesses(val)
            blocks = original, binary, affine, old
            prior = {k: dict(cut=1.) for k in q.pg.ARMS}
            prior[q.FULL] = dict(cut=cut)
            prior[q.BASE] = dict(cut=old[q.BASE]["signals"]["cut"])
            z = q.pg.measure(d)
            historical = {r["arm"]: r for r in q.pg.derive(d, z, prior, original)}
            q.validate(item, d, z, prior, blocks, historical)
            for arm in (q.PIN, q.SHIFT):
                for key in ("signals", "selected", "score", "supplement_sha"):
                    bad = deepcopy(historical)
                    bad[arm][key] = "bad"
                    with self.subTest(arm=arm, field=key), self.assertRaises(ValueError):
                        q.validate(item, d, z, prior, blocks, bad)
            replay = list(q.derive(d, z, gates, q.MID+q.REL, original))
            for row in replay:
                self.assertEqual(row["action"], q.bi.HIGH if val else q.bi.LOW)
                self.assertEqual(row["signals"]["pool"], val*(6 if row["score_axis"] == "b" else 8))
                self.assertTrue(all(row[k] == original[row["action"]][k] for k in q.bi.SOURCE))
                json.dumps(row, allow_nan=False)
            changed = d.copy()
            changed[2] = 2.-val
            rows = list(q.derive(changed, q.pg.measure(changed), gates, q.MID+q.REL, original))
            for a, b in zip(replay, rows, strict=True):
                self.assertEqual(a == b, a["score_axis"] == "b")

    def test_pairing(self):
        cfg = q.config(book(fixture()))
        self.assertEqual(cfg, json.loads(json.dumps(cfg)))
        arms = cfg["arms"]
        pairs, facts = contrasts(arms)
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(facts["score_quota_mid"], [q.MID[i] for i in (0, 2, 1, 3)])
        self.assertEqual(facts["score_quota_rel"], [q.BASE, q.REL[1], q.REL[0], q.PIN])
        for a in arms:
            for ref in q.ANCHORS:
                self.assertIn((a, ref), pairs)
        q.paired.design(dict(arms=sorted({k for pair in pairs for k in pair}),
                             pairs=[list(pair) for pair in pairs], factorials=facts))


if __name__ == "__main__":
    unittest.main()
