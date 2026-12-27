"""Synthetic checks only. No registry, model, manifests or artifacts."""
import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import paired as p
import residual_effects as m

LF, LR, B, UR, UB = m.o.ACTIONS


def batch(old, new, actions, groups=None, size=None):
    n = len(actions)
    return m.Batch(np.asarray(groups if groups is not None else list(range(n))),
                   np.asarray(size if size is not None else ["calibration"]*n),
                   np.array(actions), np.array(old, float), np.array(new, float),
                   np.equal(old, new), np.not_equal(old, new))


def cutoff(vals):
    return sorted(vals)[len(vals)-len(vals)//20-1]


class TestResidual(unittest.TestCase):
    def test_true_action_and_readout(self):
        self.assertEqual(m.config()["targets"]["sm_rd_fo"], LF)
        v = m.Reading(UR, ("gate",), b"order", 1, (4.,))
        m.aligned(v, v, LR)
        for bad in (replace(v, selected=2), replace(v, output=(3.,)), replace(v, action=UB),
                    replace(v, gate=("drift",)), replace(v, order=b"other")):
            with self.assertRaises(ValueError):
                m.aligned(bad, v, LR)
        m.aligned(replace(v, order=b"other"), v, UR)

    def test_weighted_fit_matches_expanded_group_holdout(self):
        # First group has two target rows and one unaffected row. A different group has no shift.
        cal = batch([0, 1, 2, 3, 4, 5], [2, 7, 2, 3, 4, 17],
                    [LR, LR, B, LF, LR, LR], list("aaabcd"))
        wc = np.array([[1]*6, [2, 2, 2, 1, 0, 1], [0, 0, 0, 9, 10, 3],
                       [0, 0, 0, 0, 0, 4], [0, 0, 0, 2, 0, 0]])
        x = batch([0, 10], [2, 10], [LR, B], size=["tiny", "normal"])
        mu, scores, cuts = m.infer(x, cal, LR, wc)
        for j, weight in enumerate(wc):
            inds = [i for i, n in enumerate(weight) for _ in range(n)]
            def average(holdout=None):
                diffs = [cal.actual[i]-cal.parent[i] for i in inds
                         if cal.action[i] == LR and cal.groups[i] != holdout]
                return sum(diffs)/len(diffs) if diffs else np.nan
            np.testing.assert_allclose(mu[j], average())
            np.testing.assert_allclose(scores["shift"][j], [average(), 10.])
            np.testing.assert_allclose(scores["centered"][j], [2.-average(), 10.])
            for name, raw, sign in (("parent", cal.parent, 0), ("actual", cal.actual, 0),
                                    ("shift", cal.parent, 1), ("centered", cal.actual, -1)):
                vals = [raw[i] + (sign*average(cal.groups[i]) if sign and cal.action[i] == LR else 0)
                        for i in inds]
                expected = cutoff(vals) if np.isfinite(vals).all() else np.nan
                np.testing.assert_allclose(cuts[name][j], expected)
        self.assertTrue(np.isnan(cuts["shift"][3]))
        self.assertEqual(cuts["centered"][4], 3.)

    def test_indirect_tied_loss_fixed_vs_refit(self):
        # Uniform translation of LR. The untouched UB positive now lands on the product cutoff.
        cal = batch([0]*20, [2]*18+[0, 0], [LR]*18+[LF, B])
        x = batch([2, 0, 0, 3], [2, 2, 2, 3], [UB, LR, LR, B],
                  size=["tiny", "tiny", "normal", "other"])
        tables = {k: [] for k in m.TABLES}
        part = m.part({"target": LR}, x, cal, np.ones((2, 4), int), np.ones((2, 20), int), tables)
        rows = {(v["endpoint"], v["policy"]): v for v in m.effects({}, [part])}
        fixed, own = (rows["tiny_recall", k] for k in ("fixed", "own"))
        self.assertEqual(fixed["actual_point"], 50)
        self.assertEqual(own["actual_point"], -50)
        self.assertEqual(own["cut_on_actual_point"], -100)
        self.assertEqual(own["cut_on_parent_point"], -50)
        self.assertEqual(own["other_net_point"], -50)
        self.assertEqual(own["shift_repeated_lost"], 1)
        self.assertEqual(own["centered_point"], 0)
        self.assertEqual(rows["fpr", "fixed"]["lost"], 1)
        self.assertEqual(rows["fpr", "own"]["lost"], 0)
        unchanged_loss = next(v for v in tables["flows"] if v["action"] == UB)
        self.assertEqual((unchanged_loss["same_set_lost"], unchanged_loss["bits"]), (1, "1100"))
        self.assertEqual(tables["products"][0]["excess_point"], 0.)

    def test_no_donors_and_one_group_are_distinct(self):
        x = batch([2, 0], [3, 0], [LR, B], size=["tiny", "normal"])
        w = np.ones((2, 2), int)
        for a in (B, LR):
            cal = batch([0, 0], [0, 0], [a, B])
            data = {k: [] for k in m.TABLES}
            part = m.part({"target": LR}, x, cal, w, w, data)
            self.assertFalse(part[0])
            rows = {(v["endpoint"], v["policy"]): v for v in m.effects({}, [part])}
            self.assertEqual(rows["tiny_recall", "own"]["actual_valid"], 1)
            self.assertEqual(rows["tiny_recall", "own"]["shift_valid"], 0)
            self.assertEqual(rows["tiny_recall", "fixed"]["shift_valid"], int(a == LR))
            self.assertEqual(rows["fpr", "own"]["shift_valid"], int(a == B))
            self.assertEqual(rows["fpr", "fixed"]["shift_point"], 0.)

    def test_ranks_exclude_group_and_keep_ties(self):
        d = batch([1, 1, 2, 3], [3, 1, 1, 2], [LR]*4, list("abcc"))
        q = m.rank_row({}, d, np.ones(4, bool))
        self.assertEqual((q["pairs"], q["tied_parent_only"], q["tied_actual_only"]), (5, 1, 1))
        self.assertEqual((q["concordant"], q["reversed"]), (1, 2))
        self.assertEqual(q["tau_b"], -0.25)
        q = m.rank_row({}, d, d.groups == "b", d.groups == "c")
        self.assertEqual((q["parent_win"], q["actual_win"]), (0., .25))

    def test_real_comparisons_equal_paired(self):
        ids = {}
        readings = {a: {} for a in (*m.o.ROUTERS, *m.SPECS)}
        pred = {a: {} for a in readings}
        for prod in ("p2", "p1"):
            for j in range(34):
                i = prod + str(j)
                role = "calibration" if j < 24 else "A"
                pos = j >= 29
                ids[i] = dict(id=i, role=role, dataset="demo", product=prod, label=int(pos), tiny=j >= 31,
                              group_id=prod+str(0 if j == 1 else j))
                action = [LR, LF, B, UB][j % 4]
                for a in readings:
                    changed = a in m.SPECS and m.SPECS[a][1] == action
                    val = float((j % 5) + int(changed)*(1 if j % 3 else -2))
                    sel = 2 if changed else 1
                    readings[a][i] = m.Reading(action, (), b"o", sel, (val,))
                    pred[a][i] = val if role == "calibration" else (val, "demo", int(pos), 1, sel)
        with patch.multiple(p, REPS=37, BASE=38):
            result = m.analyze(ids, readings)
            design = dict(arms=list(pred), pairs=m.config()["pairs"])
            summary, _ = p.quality(ids, pred, design, io.StringIO())
            for q in result["effects"]:
                t = next(t for t in summary["pairs"] if t["candidate"] == q["candidate"])
                ref = t if q["policy"] == "own" else t["fixed_threshold"]
                for k, v in ref[q["endpoint"]].items():
                    self.assertEqual(q["actual_" + k], v)


if __name__ == "__main__":
    unittest.main()

