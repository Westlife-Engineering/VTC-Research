"""Synthetic D133 cases. No files, inference or model state."""
from copy import deepcopy
import json
import unittest

import numpy as np

import deletion_stats as ds
import paired
import propagation_stats as ps
from test_propagation_stats import cal, example, find


def image(p, i, scores=(0., 0., 1.), **kwargs):
    r = example(p, i, **kwargs)
    for s in r["swaps"]:
        s["drop"] = None
        if s["status"] != "ok":
            continue
        d = s["drop"] = {}
        for a, h in s["hits"].items():
            k = (576 if a == "F" else 192) - 2*h
            values = scores if k else (None, None, None)
            if not h:
                values = (r["base"][a], s["control_scores"][a]["common"], s["treated_scores"][a]["common"])
            d[a] = dict(k=k, base=values[0], control=values[1], treated=values[2])
    return r


class Deletion(unittest.TestCase):
    def test_baselines_strict_cut_and_scope(self):
        data = cal("p") + [image("p", 0), image("p", 1, fail=True), image("p", 2, hits=(96, 0, 96))]
        before = deepcopy(data)
        out = ds.analyze(data, reps=49)
        self.assertEqual(data, before)
        self.assertEqual(tuple(out), ds.TABLES)
        json.dumps(out, allow_nan=False)
        for table in out.values():
            self.assertTrue(all(list(r) == list(table[0]) for r in table))
        for r in data:
            r["swaps"].reverse()
        self.assertEqual(out, ds.analyze(data[::-1], reps=49))
        for name, raw, call in (("common", 2., 100.), ("drop", -1., -100.), ("interaction", -3., -200.)):
            r = find(out["effects"], component=name)
            self.assertEqual((r["n"], r["ok"], r["insufficient_controls"], r["empty"], r["used"]),
                             (3, 2, 1, 1, 1))
            self.assertEqual((r["score"], r["alarm_pp"], r["k_min"], r["k_mean"], r["k_max"]),
                             (raw, call, 188, 188., 188))
        drop = find(out["effects"], component="drop")
        self.assertEqual((drop["base_score"], drop["control_shift"], drop["treated_shift"]), (0., 0., 1.))
        self.assertEqual((drop["control_alarm_shift_pp"], drop["treated_alarm_shift_pp"]), (0., 100.))
        interaction = find(out["effects"], component="interaction")
        self.assertEqual((interaction["control_shift"], interaction["treated_shift"]), (-1., 2.))
        no_hit = find(out["groups"], arm="M", component="interaction", group="no_hit")
        self.assertEqual((no_hit["score"], no_hit["alarm_pp"], no_hit["score_tied"]), (0., 0., 2))
        self.assertIsNone(no_hit["largest_abs_share"])
        full = find(out["effects"], arm="F", component="drop")
        self.assertEqual((full["k_min"], full["k_max"], full["k_mean"]), (384, 572, 478.))
        omitted = find(out["leave_one"], component="drop", omitted="p")
        for k in ("score", "alarm", "treated_shift", "control_shift", "treated_alarm_shift", "control_alarm_shift"):
            self.assertIsNone(omitted[k+"_reversed"])

    def test_side_reversals_and_actual_alarm_transitions(self):
        # Equal control and treatment scores mask a shared deletion sensitivity.
        data = cal("a")+cal("b")+[image("a", i, (1., -2., -2.)) for i in (0, 1)]
        data.append(image("b", 0, (0., 1., 1.)))
        out = ds.analyze(data, reps=9)
        drop = find(out["leave_one"], component="drop", omitted="a")
        self.assertEqual((drop["score_reversed"], drop["alarm_reversed"]), (0, 0))
        for side in ("control", "treated"):
            self.assertEqual(drop[side+"_shift_reversed"], 1)
            self.assertEqual(drop[side+"_alarm_shift_reversed"], 1)
        for group in ("all", "hit"):
            c = find(out["groups"], component="common", group=group)
            d = find(out["groups"], component="drop", group=group)
            diff = find(out["groups"], component="interaction", group=group)
            fields = ("control_gain", "control_loss", "treated_gain", "treated_loss")
            self.assertEqual(tuple(c[k] for k in fields), (0, 0, 0, 3))
            self.assertEqual(tuple(d[k] for k in fields), (1, 2, 1, 2))
            self.assertEqual(tuple(diff[k] for k in fields), (None,)*4)
            self.assertAlmostEqual(diff["treated_alarm_shift_pp"], 200/3)
        for row in out["groups"]:
            for side in ("control", "treated"):
                if row["component"] == "interaction":
                    self.assertIsNone(row[side+"_gain"])
                    self.assertIsNone(row[side+"_loss"])
                elif row["used"]:
                    net = row[side+"_gain"] - row[side+"_loss"]
                    self.assertEqual(row[side+"_alarm_shift_pp"], 100*net/row["used"])

    def test_leave_product_and_spread(self):
        data = cal("a")+cal("b")+cal("z")+[
            image("a", 0, (0., 3., -1.)), image("a", 1, (1., 3., -1.)),
            image("b", 0, (1., -1., 2.), reverse=True), example("z", 0, "normal")]
        data[-3]["swaps"][0]["treated_sq"] = 1.  # energy tie belongs to not_treated_larger
        out = ds.analyze(data, reps=13)
        r = find(out["leave_one"], component="drop", omitted="a")
        self.assertEqual((r["score"], r["alarm_pp"], r["score_reversed"], r["alarm_reversed"]),
                         (-3., -100., 1, 1))
        row = find(out["groups"], component="drop", group="all")
        self.assertEqual((row["score_up"], row["score_down"], row["score_abs_sum"]), (2, 1, 11.))
        self.assertEqual((row["score_p50"], row["largest_abs_share"]), (4., 4/11))
        group = find(out["groups"], component="drop", group="not_treated_larger")
        self.assertEqual((group["used"], group["score"]), (2, .5))
        for name in ("effects", "leave_one"):
            for row in ps.analyze(data, reps=13)[name]:
                if row["component"] == "common":
                    keys = {k: row[k] for k in ("arm", "donor", "component", "dataset", "omitted") if k in row}
                    got = find(out[name], **keys)
                    for k in row.keys() & got.keys():
                        self.assertEqual(row[k], got[k], (name, keys, k))

    def test_full_group_expansion(self):
        calibration = [example("p", j, "cal", group=max(1, j), scores=(v, v, v))
                       for j, v in enumerate([-2.]*18+[-1., 0., 1.])]
        a = [image("p", j, (0., float(j), 1.), group=j//2, reverse=j == 2, fail=j >= 3)
             for j in range(6)]
        a.append(example("p", 6, "normal"))
        out = ds.analyze(a+calibration)
        original = ps.analyze(a+calibration)
        for row in original["effects"]:
            if row["component"] == "common":
                got = find(out["effects"], row["arm"], row["donor"], "common")
                for k in row.keys() & got.keys():
                    self.assertEqual(row[k], got[k], k)
        re, rc = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
        wa, wc = (paired.weights(part, rng)[0][:paired.BASE] for part, rng in ((a, re), (calibration, rc)))
        values = []
        for wx, wy in zip(wa, wc, strict=True):
            ordered = sorted(r["base"]["R"] for r, n in zip(calibration, wy) for _ in range(n))
            cut = ordered[len(ordered)-len(ordered)//20-1]
            selected = [r["swaps"][0] for r, n in zip(a, wx) if r["tiny"] and r["swaps"][0]["status"] == "ok"
                        for _ in range(n)]
            self.assertEqual(len(selected), 2*wx[0]+wx[2])
            if not selected:
                continue
            diffs = []
            for s in selected:
                c, t = [s[key]["R"]["common"] for key in ("control_scores", "treated_scores")]
                v = s["drop"]["R"]
                x, y = v["control"], v["treated"]
                alarm = int(x > cut)-int(y > cut)-int(c > cut)+int(t > cut)
                diffs.append([x-y-c+t, 100*alarm, x-v["base"]-c+1., y-v["base"]-t+1.])
            values.append(np.mean(diffs, axis=0))
        result = find(out["effects"], component="interaction")
        self.assertTrue(0 < result["valid"] == len(values)-1 < paired.REPS)
        fields = ("score", "alarm_pp", "control_shift", "treated_shift")
        np.testing.assert_allclose([result[k] for k in fields], values[0])
        for edge, v in zip(("lo", "hi"), np.percentile(values[1:], [2.5, 97.5], axis=0)):
            keys = [("alarm" if k == "alarm_pp" else k)+"_"+edge for k in fields]
            np.testing.assert_allclose([result[k] for k in keys], v, atol=1e-12)

    def test_no_support_and_bad_deletions(self):
        for row in (image("p", 0, fail=True), image("p", 0, hits=(96, 0, 96)), example("p", 0, "normal")):
            results = ds.analyze(cal("p")+[row], reps=5)
            json.dumps(results, allow_nan=False)
            r = find(results["effects"], component="common")
            self.assertEqual((r["used"], r["valid"], r["score"], r["alarm_lo"]), (0, 0, None, None))
        for h, change in ((2, dict(k=192)), (2, dict(base=True)), (2, dict(control=float("nan"))),
                          (2, dict(treated=None)), (0, dict(base=5.)), (96, dict(control=0.))):
            row = image("p", 0, hits=(h, 0, max(h, 2)))
            row["swaps"][1]["drop"]["R"].update(change)
            with self.subTest(h=h, change=change), self.assertRaises(ValueError):
                ds.analyze(cal("p")+[row], reps=2)
        for failure, replacement in ((True, {}), (False, None)):
            row = image("p", 0, fail=failure)
            row["swaps"][0]["drop"] = replacement
            with self.assertRaises(ValueError):
                ds.analyze(cal("p")+[row], reps=2)


if __name__ == "__main__":
    unittest.main()
