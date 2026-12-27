"""D114j. Synthetic examples only, with explicit calibration and group expansion."""
from copy import deepcopy
import json
import unittest

import numpy as np

import paired
import propagation_stats as ps


def example(product, j, kind="tiny", *, group=None, scores=(1., -1., 0.), fail=False,
            branch="H", hits=(2, 0, 2), reverse=False):
    role = "calibration" if kind == "cal" else "A"
    prefix = product + "-" + role
    row = dict(dataset="D", product=product, role=role, id=f"{prefix}-{j:02d}",
               group_id=f"{prefix}-{j if group is None else group:02d}", branch=branch,
               label=int(kind in ("tiny", "other")), tiny=kind == "tiny",
               base=dict(zip(ps.ARMS, scores, strict=True)), swaps=[])
    if not row["tiny"]:
        return row
    for donor in (0, 1):
        s = dict(donor=donor, hits=dict(zip(ps.ARMS, hits, strict=True)),
                 status="insufficient_controls" if fail else "ok", treated_sq=4.,
                 control_sq=None, mismatch_sq=None, max_gap=None, treated_scores={}, control_scores={})
        if not fail:
            s.update(control_sq=1., mismatch_sq=1., max_gap=1.)
            c, t = s["control_scores"], s["treated_scores"]
            for a in ps.ARMS:
                c[a] = dict(local=1., far=0., both=1., common=2.)
                t[a] = dict(local=-1., far=-1., both=1., common=0.)
                if not s["hits"][a]:
                    for z in (t[a], c[a]):
                        z["local"] = row["base"][a]
                        z["both"] = z["common"] = z["far"]
                if 2*s["hits"][a] == (576 if a == "F" else 192):
                    c[a]["common"] = t[a]["common"] = row["base"][a]
                if bool(donor) != reverse:
                    c[a], t[a] = t[a], c[a]
            if reverse:
                s.update(treated_sq=1., control_sq=4.)
        row["swaps"].append(s)
    return row


def cal(product):
    return [example(product, j, "cal", scores=(0., 0., 0.)) for j in range(20)]


def find(table, arm="R", donor=0, component="far", **where):
    keys = dict(arm=arm, donor=donor, component=component, **where)
    row, = [r for r in table if all(r[k] == v for k, v in keys.items())]
    return row


class Propagation(unittest.TestCase):
    def test_paired_components_and_denominators(self):
        data = cal("p") + [example("p", 0), example("p", 1, fail=True)]
        before = deepcopy(data)
        out = ps.analyze(data, reps=31)
        self.assertEqual(data, before)
        self.assertEqual(tuple(out), ps.TABLES)
        json.dumps(out, allow_nan=False)
        for r in data:
            r["swaps"].reverse()
        self.assertEqual(out, ps.analyze(data[::-1], reps=31))
        values = {"local": (2., 100.), "far": (1., 0.), "both": (0., 0.),
                  "local_share": (.5, 50.), "far_share": (-.5, -50.), "interaction": (-3., -100.),
                  "common": (2., 100.)}
        for d in (0, 1):
            for tag, (score, alarm) in values.items():
                r = find(out["effects"], donor=d, component=tag)
                self.assertEqual((r["n"], r["ok"], r["valid_n"]), (2, 1, 31))
                sign = 1-2*d
                self.assertEqual((r["score"], r["alarm_pp"]), (sign*score, sign*alarm))
                self.assertEqual((r["score_n"], r["alarm_n_pp"]), (sign*score/2, sign*alarm/2))
        row = find(out["groups"], group="R_only", component="local")
        self.assertEqual((row["base_tp_all"], row["base_tp"], row["treated_loss"],
                          row["control_gain"], row["control_only"]), (2, 1, 1, 0, 1))
        self.assertEqual((row["target_n"], row["hit_n"], row["max_gap"]), (2, 2, 1.))
        self.assertEqual(find(out["groups"], "M", group="no_hit")["no_hit_checked"], 1)
        self.assertEqual(find(out["effects"], "M", component="local")["score"], 0.)
        self.assertEqual(find(out["effects"], "M", component="both")["score"], 1.)
        self.assertEqual(find(out["effects"], "M", component="common")["score"], 1.)
        shared = find(out["effects"], component="common")
        self.assertEqual((shared["control_shift"], shared["treated_shift"]), (1., -1.))
        self.assertEqual((shared["control_alarm_shift_pp"], shared["treated_alarm_shift_pp"]), (0., -100.))
        g = find(out["groups"], group="R_only", component="common")
        self.assertEqual((g["n"],g["ok"],g["control_only"],g["treated_loss"]), (2,1,1,1))
        self.assertIsNone(find(out["effects"])["control_shift"])
        self.assertIsNone(find(out["leave_one"], omitted="p")["score_reversed"])

    def test_leave_product_and_original_groups(self):
        data = cal("a")+cal("b")+cal("z")+[
            example("a", 0), example("a", 1, scores=(1., 1., -1.), hits=(1, 2, 2)),
            example("b", 0, scores=(-1., 1., -1.), reverse=True, branch="L"),
            example("z", 0, "normal"), example("z", 1, "other")]
        out = ps.analyze(data, reps=10)
        r = find(out["leave_one"], component="local", omitted="a")
        self.assertEqual((r["ok"], r["score"], r["score_reversed"], r["alarm_reversed"]), (1, -2., 1, 1))
        common = find(out["leave_one"], component="common", omitted="a")
        self.assertEqual((common["score"], common["alarm_pp"], common["score_reversed"],
                          common["alarm_reversed"]), (-2.,-100.,1,1))
        self.assertEqual((common["control_shift"],common["treated_shift"],
                          common["control_alarm_shift_pp"],common["treated_alarm_shift_pp"]), (1.,3.,0.,100.))
        self.assertEqual(find(out["leave_one"], omitted="z")["ok"], 3)
        for group in ("R_only", "M_only", "partial_hit", "control_larger", "L", "both_alarm"):
            self.assertEqual(find(out["groups"], group=group)["ok"], 1)
        actual, = [r for r in out["actual"] if r["arm"] == "R" and r["product"] == "*"]
        self.assertEqual((actual["n"], actual["tiny"], actual["tiny_tp"], actual["tp"], actual["fp"]),
                         (5, 3, 2, 3, 1))

    def test_expanded_group_oracle(self):
        cal_rows = [example("p", j, "cal", group=max(1, j), scores=(v, v, v))
                    for j, v in enumerate([-2.]*18+[-1., 0., 1.])]
        # Three tiny groups have respectively two, one and zero good matches.
        # A draw is empty only if every selected tiny group is the third one.
        a = [example("p", j, group=j//2, reverse=j in (2, 3), fail=j >= 3) for j in range(6)]
        a.extend([example("p", 6, "normal"), example("p", 7, "normal"), example("p", 8, "other")])
        out = ps.analyze(cal_rows+a)
        re, rc = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
        wa = paired.weights(a, re)[0][:paired.BASE]
        wc = paired.weights(cal_rows, rc)[0][:paired.BASE]
        values, common = [], []
        for wx, wy in zip(wa, wc, strict=True):
            cal_y = sorted(r["base"]["R"] for r, n in zip(cal_rows, wy) for _ in range(n))
            cut = cal_y[len(cal_y)-len(cal_y)//20-1]
            matched = [r["swaps"][0] for r, n in zip(a, wx) if r["tiny"]
                       and r["swaps"][0]["status"] == "ok" for _ in range(n)]
            self.assertEqual(len(matched), 2*int(wx[0])+int(wx[2]))
            self.assertEqual(not matched, wx[4] == 3)
            raw, call = [], []
            for s in matched:
                def share(f):
                    c, t = (s[k]["R"] for k in ("control_scores", "treated_scores"))
                    delta = lambda k: f(c[k])-f(t[k])
                    return (delta("far")+delta("both")-delta("local"))/2
                raw.append(share(float))
                call.append(share(lambda y: int(y > cut)))
            values.append([sum(raw)/len(raw), 100*sum(call)/len(call)] if raw else None)
            if matched:
                # Independent expansion of the common complement and each shift.
                # All original R scores in this fixture equal 1.
                c, t = ([s[k]["R"]["common"] for s in matched] for k in ("control_scores","treated_scores"))
                n = len(matched)
                raw_c, raw_t = (sum(v)/n-1. for v in (c,t))
                call_c, call_t = (100*(sum(z > cut for z in v)-n*int(1. > cut))/n for v in (c,t))
                common.append([raw_c-raw_t, call_c-call_t, raw_c, raw_t, call_c, call_t])
        row = find(out["effects"], component="far_share")
        kept = [v for v in values[1:] if v is not None]
        self.assertEqual(row["valid"], len(kept))
        self.assertGreater(len(kept), 0)
        self.assertLess(len(kept), 2000)
        self.assertEqual([row["score"], row["alarm_pp"]], values[0])
        ci = np.percentile(kept, [2.5, 97.5], axis=0)
        np.testing.assert_allclose([[row["score_lo"], row["alarm_lo"]],
                                    [row["score_hi"], row["alarm_hi"]]], ci, rtol=0, atol=1e-12)
        row = find(out["effects"], component="common")
        self.assertEqual(row["valid"], len(common)-1)
        fields = ("score","alarm_pp","control_shift","treated_shift",
                  "control_alarm_shift_pp","treated_alarm_shift_pp")
        np.testing.assert_allclose([row[k] for k in fields], common[0], rtol=0, atol=1e-12)
        for edge, expected in zip(("lo","hi"), np.percentile(common[1:], [2.5,97.5], axis=0)):
            keys = [("alarm" if k == "alarm_pp" else k)+"_"+edge for k in fields]
            np.testing.assert_allclose([row[k] for k in keys], expected, rtol=0, atol=1e-12)

    def test_common_is_not_a_fourth_share(self):
        data = cal("p")+[example("p", 0)]
        before = ps.analyze(data, reps=5)
        data[-1]["swaps"][0]["control_scores"]["R"]["common"] = -4.
        after = ps.analyze(data, reps=5)
        for name in ("effects", "leave_one", "groups"):
            self.assertEqual(*([r for r in block[name] if r["component"] != "common"]
                               for block in (before,after)))
        common = find(after["effects"], component="common")
        self.assertEqual((common["score"], common["alarm_pp"]), (-4.,0.))
        # T and C exhaust all active R rows, so the sole possible readout is original.
        data = cal("p")+[example("p", 0, hits=(96,0,96))]
        row = find(ps.analyze(data, reps=3)["effects"], component="common")
        self.assertEqual((row["control_shift"], row["treated_shift"]), (0.,0.))
        data[-1]["swaps"][1]["control_scores"]["R"]["common"] = -1.
        with self.assertRaisesRegex(ValueError, "empty common"):
            ps.analyze(data, reps=2)

    def test_unmatched_and_missing(self):
        for item in (example("p", 0, fail=True), example("p", 0, "normal")):
            out = ps.analyze(cal("p")+[item], reps=3)
            r = find(out["effects"])
            self.assertEqual((r["ok"], r["score"], r["alarm_lo"], r["valid"]), (0, None, None, 0))
            self.assertEqual(r["score_n"], 0. if item["tiny"] else None)
            common = find(out["effects"], component="common")
            self.assertIsNone(common["control_shift"])
            self.assertIsNone(common["treated_alarm_shift_pp_hi"])
            self.assertIsNone(find(out["groups"], group="all")["treated_sq"])
            json.dumps(out, allow_nan=False)

    def test_bad_evidence(self):
        for side in ("control_scores", "treated_scores"):
            for part in ("local", "both", "far", "common"):
                row = example("p", 0)
                row["swaps"][1][side]["M"][part] += 1.
                with self.assertRaisesRegex(ValueError, "no-hit"):
                    ps.analyze(cal("p")+[row], reps=2)
        row = example("p", 0)
        del row["swaps"][0]["control_scores"]["R"]["common"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ps.analyze(cal("p")+[row], reps=2)
        for edit in (dict(donor=0), dict(hits=dict(R=1, M=0, F=2)), dict(status="unknown"),
                     dict(treated_sq=-1.), dict(control_sq=None), dict(max_gap=np.nan),
                     dict(treated_scores={})):
            row = example("p", 0)
            row["swaps"][1].update(edit)
            with self.assertRaises(ValueError):
                ps.analyze(cal("p")+[row], reps=2)
        rows = cal("p")+[example("p", 0)]
        for edit in (dict(group_id=rows[0]["group_id"]), dict(id=rows[0]["id"]),
                     dict(tiny=False), dict(role="calibration"), dict(swaps=[])):
            with self.assertRaises(ValueError):
                ps.analyze(rows[:-1]+[dict(rows[-1], **edit)], reps=2)


if __name__ == "__main__":
    unittest.main()
