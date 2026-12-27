"""R111 synthetic retrospective attribution. No assets, models or manifests."""
from copy import deepcopy
import json
import unittest

import numpy as np

import swap_effects as s


def image(name, y=1, *, product="p", group=None, tiny=True, role="A",
          base=(2., 2., 3.), status="ok", sign=1):
    swaps = []
    if y:
        hit, pool = {"ok": (1, 3), "no_hit": (0, 3), "empty_allowed": (0, 0),
                     "insufficient_controls": (3, 1)}[status]
        for arm, scope, donor in s.KEYS:
            ok = status == "ok"
            level = float("RMF".index(arm)+1)
            positive = (sign > 0) != bool(donor)
            swaps.append(dict(arm=arm, scope=scope, donor=donor, status=status,
                              allowed_n=hit+pool, hit_n=hit, pool_n=pool,
                              treated_sq=4.*hit, control_sq=1. if ok else None,
                              mismatch_sq=1. if ok else None, max_gap=1. if ok else None,
                              control_score=level+int(positive) if ok else None,
                              treated_score=level+int(not positive) if ok else None))
    return dict(id=product+role+name, product=product, dataset="D", role=role,
                group_id=product+role+(group or name), label=y, tiny=bool(y and tiny),
                base=dict(zip("RMF", base)), branch="L" if tiny else "H", swap=swaps)


def cal(product="p"):
    return image("normal", 0, product=product, role="calibration", base=(1., 2., 3.))


def one(rows, **match):
    rec, = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return rec


class SwapEffectsTest(unittest.TestCase):
    def test_control_and_treated_reversals(self):
        data = [image("r"), image("m", tiny=False, base=(1., 3., 4.)),
                image("a_normal", 0), cal()]
        src = deepcopy(data)
        out = s.evaluate(data, reps=11)
        self.assertEqual(data, src)
        self.assertEqual(out, s.evaluate(data[::-1], reps=11))
        json.dumps(out, allow_nan=False)
        self.assertEqual([len(out[k]) for k in
                          ("actual", "effects", "intervals", "leave_one", "exclusive")],
                         [6, 30, 360, 30, 12])
        a = one(out["actual"], product="*", arm="R")
        self.assertEqual((a["tiny_tp"], a["tp"], a["fp"], a["cal_fp"]), (1, 1, 1, 0))
        self.assertEqual(one(out["actual"], product="p", arm="F")["cut"], 3.)
        e = one(out["effects"], arm="R", scope="all", donor=0, size="all")
        self.assertEqual((e["ct_rescue"], e["ct_loss"], e["tb_loss"], e["cb_rescue"]), (2, 0, 1, 1))
        self.assertEqual((e["ct_score_ok"], e["ct_alarm_n_pp"], e["tb_alarm_ok_pp"]), (1., 100., -50.))
        self.assertEqual((e["H_ok"], e["L_ok"], e["base_tp"]), (1, 1, 1))
        for direction, size in (("R_only", "tiny"), ("M_only", "other")):
            for donor in (0, 1):
                q = one(out["exclusive"], direction=direction, size=size, donor=donor)
                self.assertEqual((q["n"], q["hit"], q["ok"]), (1, 1, 1))
                self.assertEqual((q["control_only"], q["treated_only"]), (1-donor, donor))
                self.assertEqual(q["net_n_pp"], 100-200*donor)
                self.assertEqual(q["net_n_pp_valid"], 11)

    def test_unmatched_not_imputed(self):
        data = [image(k, status=k) for k in ("ok", *s.FAILURES)] + [cal()]
        out = s.evaluate(data, reps=31)
        meta = dict(arm="R", scope="exclusive", donor=0, size="tiny")
        q = one(out["effects"], **meta)
        self.assertEqual((q["n"], q["ok"], q["hit_images"]), (4, 1, 2))
        self.assertEqual([q[k] for k in s.FAILURES], [1]*3)
        self.assertEqual((q["ct_score_ok"], q["ct_score_n"]), (1., .25))
        self.assertEqual((q["ct_alarm_ok_pp"], q["ct_alarm_n_pp"]), (100., 25.))
        self.assertEqual((q["treated_sq"], q["control_sq"], q["rms_gap"]), (4., 1., 1.))
        e = one(out["exclusive"], **meta)
        self.assertEqual((e["n"], e["hit"], e["ok"], e["control_only"]), (4, 2, 1, 1))
        empty = one(out["effects"], **dict(meta, size="other"))
        self.assertIsNone(empty["ct_score_n"])
        self.assertIsNone(empty["max_gap"])
        a = one(out["intervals"], **dict(meta, size="other"), measure="ct_score_ok")
        self.assertEqual((a["point"], a["lo"], a["hi"], a["valid"]), (None, None, None, 0))
        no = s.evaluate([image("x", status="no_hit"), cal()], reps=3)
        row = one(no["effects"], **meta)
        self.assertIsNone(row["ct_alarm_ok_pp"])
        self.assertEqual(row["ct_alarm_n_pp"], 0.)

    def test_exclusive_membership_recomputed_per_draw(self):
        # Only the resamples drawing both calibration images from the first
        # group put R above threshold. A fixed original membership would fail.
        data = [image("a", base=(1., -1., 0.)),
                image("c0", 0, role="calibration", base=(0., 0., 0.)),
                image("c1", 0, role="calibration", base=(2., 0., 0.))]
        for swap in data[0]["swap"]:
            swap.update(control_score=1., treated_score=0.)
        out = s.evaluate(data, seed=42, reps=100)
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[1])
        above = (rng.integers(2, size=(100, 2)) == 0).all(1)
        meta = dict(arm="R", scope="exclusive", donor=0, size="tiny")
        q = one(out["exclusive"], **meta)
        self.assertEqual(q["n"], 0)
        self.assertIsNone(q["control_only_n_pp"])
        self.assertEqual(q["control_only_n_pp_valid"], int(above.sum()))
        self.assertGreater(q["control_only_n_pp_valid"], 0)
        self.assertEqual(q["control_only_n_pp_lo"], 100.)
        a = one(out["intervals"], **meta, measure="ct_alarm_n_pp")
        np.testing.assert_array_equal([a["lo"], a["hi"]], np.percentile(100.*above, [2.5,97.5]))

    def test_group_integrity_omission_and_strict_cut(self):
        data = [image("a", group="same"), image("b", group="same"),
                image("c"), image("d", group="mixed", tiny=False),
                image("e", group="mixed"), image("f", 0)]
        w = s._weights(data, 50, np.random.default_rng(7))
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, 3], w[:, 4])
        self.assertTrue(np.all(w[:, 0]+w[:, 2] == 2))
        self.assertTrue(np.any(w[:, 0] != 1))
        data += [cal(), image("negative", product="q", sign=-1), cal("q")]
        out = s.evaluate(data, reps=13)
        q = one(out["leave_one"], arm="R", scope="all", donor=0, size="all", omitted="p")
        self.assertEqual((q["ct_alarm_reversed"], q["ct_score_reversed"]), (1, 1))
        self.assertEqual((q["ct_score_ok"], q["ct_alarm_n_pp"]), (-1., -100.))
        scores = np.array([0.]*17+[1.,1.,2.])
        w = np.ones((2,20), np.int32)
        w[1,0] = 0
        w[1,-1] = 2
        np.testing.assert_array_equal(s._threshold(scores, w), [1., 2.])

    def test_energy_partition_respects_pre_intervention_winners(self):
        rows = [image("small", sign=-1), image("large"), image("tie", base=(2., 3., 4.)),
                image("empty", status="no_hit"), cal()]
        for r in rows[0]["swap"]:
            r.update(treated_sq=1., control_sq=4.)
        for r in rows[2]["swap"]:
            r.update(control_sq=4., mismatch_sq=0., max_gap=0.)
        out = s.evaluate(rows, reps=3)
        self.assertEqual(len(out["balance"]), 126)
        for donor in (0, 1):
            items = out["balance"]
            k = dict(arm="R", scope="exclusive", donor=donor, size="tiny")
            for cohort in ("matched", "winner"):
                subset = dict(k, cohort=cohort)
                hi = one(items, **subset, energy="treated_larger")
                lo = one(items, **subset, energy="control_larger")
                tie = one(items, **subset, energy="equal")
                self.assertEqual((hi["ok"], lo["ok"], tie["ok"]), (1, 1, int(cohort=="matched")))
                self.assertEqual((hi["ct_net"], lo["ct_net"]), (1-2*donor, 2*donor-1))
                self.assertEqual(lo["ct_score"], -hi["ct_score"])
                self.assertEqual(tie["ct_score"] is None, cohort=="winner")

    def test_input_failures(self):
        for change in [dict(donor=4), dict(arm="M"), dict(status="no_hit"),
                       dict(pool_n=0), dict(control_score=None), dict(treated_sq=-1.),
                       dict(max_gap=np.nan), dict(allowed_n=5, hit_n=2, pool_n=3)]:
            sample = image("x")
            sample["swap"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.evaluate([sample, cal()], reps=1)
        for batch in ([image("a")], [image("a"), image("a"), cal()],
                      [dict(image("a"), swap=[]), cal()], [image("a"), dict(cal(), label=1)],
                      [image("a"), dict(cal(), group_id=image("a")["group_id"])],
                      [image("a"), dict(cal(), branch="U")]):
            with self.assertRaises(ValueError):
                s.evaluate(batch, reps=1)


if __name__ == "__main__":
    unittest.main()
