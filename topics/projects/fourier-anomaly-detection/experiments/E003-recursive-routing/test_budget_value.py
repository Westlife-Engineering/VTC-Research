"""R109 synthetic checks. No run files, devices or model imports."""
from copy import deepcopy
import json
import unittest

import numpy as np

import budget_value as bv
import paired as p


def row(name, j, side, scores, kind="tiny", *, cal=False, group=None, dataset="VisA"):
    role = "calibration" if cal else "A"
    prefix = f"{dataset}-{name}-{role}-"
    k = 0 if side == "L" else 2
    return dict(id=prefix+f"{j:03d}", dataset=dataset, product=name, role=role,
                group_id=prefix+str(j if group is None else group), branch=side,
                label=int(not cal and kind != "normal"), tiny=not cal and kind == "tiny",
                ls=scores[0], ll=scores[1], hs=scores[2], hl=scores[3],
                short=scores[k], long=scores[k+1])


def cal(name):
    return [row(name, j, "LH"[j%2], (0, 1, 0, 1), cal=True) for j in range(20)]


def one(rows, **keys):
    match, = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return match


def effect(out, *, kind="tiny", action="actual", mode="own", contrast="L-H", **keys):
    table = "products" if "product" in keys else "standardized"
    return one(out[table], kind=kind, action=action, mode=mode, contrast=contrast, **keys)


class BudgetTest(unittest.TestCase):
    def test_direction_cutoff_and_error_bound(self):
        data = cal("p")+[
            row("p", 0, "L", (0, 2, 0, 1)), row("p", 1, "H", (1, 1, 1, 1)),
            row("p", 2, "L", (1, 1, -1, 1), "normal"),
            row("p", 3, "H", (0, 1, 0, 2), "normal"),
            row("p", 4, "L", (0, 1, 0, 1), "other"),
        ]
        before = deepcopy(data)
        out = bv.evaluate(iter(data), reps=50)
        self.assertEqual(data, before)
        self.assertEqual(out, bv.evaluate(reversed(data), reps=50))
        json.dumps(out, allow_nan=False)
        for table in bv.TABLES:
            self.assertTrue(all(list(r) == list(out[table][0]) for r in out[table]))
        cut = one(out["thresholds"], action="actual")
        self.assertEqual((cut["short"], cut["long"]), (0., 1.))
        self.assertEqual(effect(out)["point"], 200.)
        self.assertEqual(effect(out, action="balanced")["point"], 150.)
        score = effect(out, mode="signed_score")
        self.assertEqual((score["point"], score["unit"]), (2., "score"))
        self.assertEqual(effect(out, kind="normal")["point"], 200.)
        self.assertEqual(effect(out, kind="normal", mode="fixed_long")["point"], 100.)
        self.assertEqual(effect(out, kind="normal", mode="signed_score")["point"], 2.)
        q = one(out["counts"], scope="dataset", branch="all", action="actual", mode="own", kind="tiny")
        self.assertEqual((q["short_wrong"], q["long_wrong"], q["rescued"], q["lost"],
                          q["oracle_wrong"], q["disagree"]), (1, 1, 1, 1, 0, 2))
        other = effect(out, kind="other")
        self.assertTrue(other["insufficient"])
        self.assertEqual((other["point"], other["lo"], other["hi"], other["valid"]), (None, None, None, 0))
        self.assertIsNone(effect(out, kind="other", product="p", contrast="H")["point"])
        self.assertEqual(effect(out, kind="other", product="p", contrast="L")["point"], 0.)
        self.assertIsNone(one(out["leave_product"], kind="tiny", action="actual", mode="own")["point"])

    def test_apparent_branch_effect_comes_only_from_the_selected_action(self):
        # Gate strata have identical readouts. L gains on every image, H loses.
        data = cal("p")+[row("p", j, side, (0, 2, 1, 1), group=j//2)
                         for j, side in enumerate("LHLH")]
        out = bv.evaluate(data, reps=12)
        self.assertEqual(effect(out)["point"], 200.)
        for action in ("always_L", "always_H", "balanced"):
            r = effect(out, action=action)
            self.assertEqual((r["point"], r["lo"], r["hi"], r["valid"]), (0., 0., 0., 12))
            self.assertTrue(r["degenerate"])

    def test_equal_products_fixed_support_and_reversal(self):
        # p: +200, q: -100, z: missing H. q always has both sides, p sometimes loses one.
        data = cal("p")+cal("q")+cal("z")+[
            row("p", 0, "L", (0, 2, 0, 2)), row("p", 1, "H", (1, 1, 1, 1)),
            row("z", 0, "L", (0, 2, 0, 2)),
        ]
        for j in range(10):
            data.append(row("q", j, "LH"[j%2], (0, 1, 0, 2), group=j//2))
        out = bv.evaluate(data, reps=128)
        r = effect(out)
        self.assertEqual((r["products_total"], r["products_common"], r["n_L"], r["n_H"]), (3, 2, 6, 6))
        self.assertGreater(r["valid"], 0)
        self.assertLess(r["valid"], 128)
        self.assertEqual((r["point"], r["lo"], r["hi"]), (50., 50., 50.))
        self.assertEqual(effect(out, contrast="L")["valid"], r["valid"])
        self.assertFalse(effect(out, product="z")["common"])
        drop = one(out["leave_product"], kind="tiny", removed="p", action="actual", mode="own")
        self.assertEqual((drop["point"], drop["reversal"]), (-100., True))
        q = one(out["counts"], scope="dataset", kind="tiny", branch="all", action="actual", mode="own")
        self.assertEqual(q["n"], 13)

    def test_expanded_paired_reference(self):
        # Variable calibration mass, ties, and grouped gates. Independently expand
        # and sort every calibration replicate. Recheck the paired contrast bounds.
        cal_rows = [row("p", j, "LH"[j%2], (j, j+1, 20-j, 21-j),
                        cal=True, group=max(j, 1)) for j in range(21)]
        a = [row("p", j, side, (17+j, 19+j%3, 21-j%3, 18+j), group=j//2)
             for j, side in enumerate("LHLHLH")]
        out = bv.evaluate(a+cal_rows)
        re, rc = [np.random.default_rng(z) for z in np.random.SeedSequence(42).spawn(2)]
        w, wc = p.weights(a, re)[0][:p.BASE], p.weights(cal_rows, rc)[0][:p.BASE]
        actual = []
        for wa, wk in zip(w, wc):
            eu = [r for r, n in zip(a, wa) for _ in range(n)]
            cu = [r for r, n in zip(cal_rows, wk) for _ in range(n)]
            k = len(cu)-len(cu)//20-1
            t, u = [sorted(r[key] for r in cu)[k] for key in ("short", "long")]
            gain = lambda r: int(r["long"] > u)-int(r["short"] > t)
            low, high = [np.mean([gain(r) for r in eu if r["branch"] == b]) for b in "LH"]
            actual.append(100*(low-high))
        goal = [actual[0], *np.percentile(actual[1:], [2.5, 97.5])]
        r = effect(out)
        self.assertEqual(r["valid"], 2000)
        np.testing.assert_allclose([r["point"], r["lo"], r["hi"]], goal, atol=1e-10, rtol=0)

    def test_invalid(self):
        data = cal("p")+[row("p", 0, "L", (1, 2, 1, 0))]
        for change in (dict(role="other"), dict(branch="X"), dict(short=0),
                       dict(hl=float("nan")), dict(group_id=data[0]["group_id"]),
                       dict(product="other"), dict(id=data[0]["id"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bv.evaluate(data[:-1]+[dict(data[-1], **change)], reps=3)
        with self.assertRaises(ValueError):
            bv.evaluate([dict(data[0], label=1), *data[1:]], reps=3)


if __name__ == "__main__":
    unittest.main()
