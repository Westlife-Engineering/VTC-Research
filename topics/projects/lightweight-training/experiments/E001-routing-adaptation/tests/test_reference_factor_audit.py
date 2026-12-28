from collections import defaultdict
from types import SimpleNamespace
import unittest

import numpy as np

from lt import reference_factor_audit as a
from lt.reference_factor import ReferenceFactorHost


def answer(i, bits, positive):
    def result(truth, raw, scores):
        keys = [key for key in scores if key != a.NONE]
        return dict(truth=truth, raw=raw, forced=max(keys, key=scores.get), scores=scores, tied=False)
    y = a.x2.QUADS[i % 4]
    changed = bits[1] == "1"
    defect = positive or bits[0] == "1"
    score = {q: (4. if q == y else 2.) for q in a.x2.QUADS}
    if changed:
        score[a.x2.QUADS[i % 4 ^ 1]] = 5.
    score[a.NONE] = 1. if defect else 9.
    return dict(vis=result("Yes" if positive else "No", "Yes" if defect else "No",
                           {"No": 1., "Yes": 2. if defect else 0.}),
                type=result("HS" if positive else a.NONE, "HS" if defect else a.NONE, {"HS": 2., a.NONE: 1.}),
                binding=result("HS@"+y if positive else a.NONE, a.NONE, {"HS@"+y: 2., a.NONE: 1.}),
                loc=result(y if positive else a.NONE, max(score, key=score.get), score))


def trace(bits):
    l, s, m = map(int, bits)
    idx = list(range(s, s+64))
    q = dict(idx=idx, sources=[[i] for i in idx], feature_sha256=str(s)*64,
             adapted_sha256=f"{2*s+m}"*64, extra_sha256=f"{2*s+m}"*64,
             meta=dict(name="wide", hw=[16, 16], k=64, evidence="map", control="aligned",
                       selected_wide=[i/512+m*.01 for i in idx]))
    return dict(id=0, slots=[dict(id=l), q], positions=[s]*4, view_id="query", route="wide")


class AuditTest(unittest.TestCase):
    def test_factor_coefficients(self):
        # Four observed first differences per role and an unequal Shapley allocation.
        v = np.array([10+2*l+3*s+5*m+6*l*s-4*l*m+12*l*s*m for l, s, m in
                      (map(int, plan) for plan in a.POLICIES)])
        effects = {k: w@v for k, w in a.coefficients().items()}
        self.assertEqual(effects["total", "111-000"], 24.)
        np.testing.assert_allclose([effects["main", r] for r in a.ROLES], [6., 9., 6.])
        np.testing.assert_allclose([effects["shapley", r] for r in a.ROLES], [7., 10., 7.])
        np.testing.assert_allclose([v for (kind, _), v in effects.items() if kind == "interaction"],
                                   [12., 2., 6., 12.])
        triple = np.eye(8)[-1]
        np.testing.assert_allclose([a.coefficients()["shapley", r]@triple for r in a.ROLES], np.ones(3)/3)

    def test_point_and_block_locks(self):
        locks = defaultdict(dict)
        row = dict(view_id="query", support_view_ids=["ref"])
        for plan in a.POLICIES:
            a.layout(trace(plan), plan, row, locks)
        for plan, bits in a.ENDS.items():
            a.layout(trace(bits), plan, row, locks)
        self.assertEqual([len(locks[k]) for k in ("ref", "pick", "map", "point", "endpoint")],
                         [2, 2, 4, 130, 2])
        for bad in ("lm", "selection", "map", "point", "position", "endpoint"):
            t = trace("000")
            if bad == "lm":
                t["slots"][0]["id"] = 1
            elif bad == "selection":
                t["slots"][1]["feature_sha256"] = "5"*64
            elif bad == "map":
                t["slots"][1]["adapted_sha256"] = "f"*64
            elif bad == "point":
                t["slots"][1]["meta"]["selected_wide"][0] = 11.
            elif bad == "position":
                t["positions"][3] = 9
            else:
                t["id"] = 4
            with self.assertRaises(ValueError):
                a.layout(t, "000", row, locks)
        # Even an unseen combination must match earlier observations at shared coordinates.
        locks = defaultdict(dict)
        a.layout(trace("000"), "000", row, locks)
        bad = trace("010")
        bad["slots"][1]["meta"]["selected_wide"][0] += 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            a.layout(bad, "010", row, locks)

    def test_visible_and_negative(self):
        positive = a.metrics(answer(0, "010", True), True)
        self.assertFalse(positive["loc"] or positive["forced_loc"] or positive["singles"])
        self.assertEqual((positive["loc_gap"], positive["loc_margin"], positive["forced_margin"]), (4, -1, -1))
        neg = a.metrics(answer(0, "000", False), False)
        self.assertNotIn("forced_loc", neg)
        self.assertTrue(neg["loc"] and neg["singles"])
        self.assertFalse(neg["alarm"] or neg["loc_alarm"])
        self.assertEqual((neg["loc_gap"], neg["loc_margin"]), (-5, 5))
        invalid = answer(1, "100", False)
        invalid["loc"]["raw"] = "invalid"
        m = a.metrics(invalid, False)
        self.assertTrue(m["loc_invalid"])
        self.assertFalse(m["loc_alarm"] or m["loc"])

    def test_paired_summary(self):
        rows = [dict(view_id=i, category=str(i//3), visibility=("visible", "normal", "invisible")[i%3])
                for i in range(24)]
        by = {plan: {i: answer(i, plan, i%3 == 0) for i in range(24)} for plan in a.POLICIES}
        tab = a.summarize({"a": rows[:12], "b": rows[12:]}, by, 64, 41)
        self.assertEqual(len(tab["arms"]), 3*3*8)
        effects = {r["factor"]: r for r in tab["effects"] if r["panel"] == "pooled"
                   and r["subset"] == "visible" and r["kind"] == "main" and r["metric"] == "loc"}
        self.assertEqual([effects[r]["delta"] for r in a.ROLES], [0., -1., 0.])
        self.assertEqual((effects["selection"]["lo"], effects["selection"]["hi"]), (-1., -1.))
        edge = next(r for r in tab["edges"] if r["panel"] == "pooled" and r["subset"] == "normal"
                    and r["a"] == "000" and r["b"] == "111" and r["metric"] == "alarm")
        self.assertEqual((edge["n"], edge["products"], edge["up"], edge["down"]), (8, 8, 8, 0))

    def test_snapshot_and_roles(self):
        self.assertEqual(a.digest(a.EXP/"configs/x4.json"), a.CONFIG)
        self.assertEqual(a.digest(a.EXP/"lt/reference_factor.py"), a.OPERATOR)
        row = dict(role="design", support_role="bank", image="a#"+"a"*64,
                   image_sha256="a"*64, view_id="q", support_view_ids=["s"],
                   supports=["b#"+"b"*64], support_sha256s=["b"*64])
        for plan in a.POLICIES:
            actual = ReferenceFactorHost(SimpleNamespace(side=448, n=256, taps=[16]), plan).trace(row)
            self.assertEqual(a.traces([row], plan), [actual])


if __name__ == "__main__":
    unittest.main()
