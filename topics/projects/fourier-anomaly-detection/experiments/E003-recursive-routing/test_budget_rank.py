"""Synthetic D124 tests. No run directories or model dependencies."""
import io
import json
import unittest

import numpy as np

import budget_rank as r
import budget_value
import paired


def product(spec, name="a"):
    """Original branch, class, long, short, optional group. Opposite action reverses length."""
    rows = []
    for j, (branch, kind, long, short, *group) in enumerate([*spec, ("L", "cal", 0, 1)]):
        fields = dict(ll=long, ls=short, hl=short, hs=long) if branch == "L" else dict(
            hl=long, hs=short, ll=short, ls=long)
        rows.append(dict(dataset="toy", product=name, id=f"{name}.{j}", branch=branch,
                         group_id=name+"-"+str(group[0] if group else j),
                         role="calibration" if kind == "cal" else "A",
                         label=int(kind in ("tiny", "other")), tiny=kind == "tiny",
                         long=long, short=short, **fields))
    return rows


def cell(out, key, kind="all", pair=0):
    entry, = (x for x in out["compact"] if x["kind"] == kind and x["cell"] == key and
              (x["candidate"], x["reference"]) == r.PAIRS[pair])
    return entry


def paired_reference(items):
    pred = {a: {} for a in r.ARMS}
    for row in items:
        for arm, col in {"r69_mad": "long", "b109_short": "short",
                         "b109_H_short": "hs" if row["branch"] == "H" else "ll",
                         "b109_L_short": "ls" if row["branch"] == "L" else "hl",
                         "b109_L72": "ls", "b109_H72": "hs",
                         "X_RO_2_FO": "ll", "X_OO_8_FO": "hl"}.items():
            x = row[col]
            pred[arm][row["id"]] = x if row["role"] == "calibration" else (x, row["branch"], None, None, None)
    design = dict(arms=list(r.ARMS), pairs=list(map(list, r.PAIRS)))
    s, d = paired.quality({x["id"]: x for x in items}, pred, design, io.StringIO())
    s.update(split="A", seed=42, resamples=2000)
    return s, d


class TestBudgetRank(unittest.TestCase):
    def test_branch_shift_improves_overall_without_conditional_gain(self):
        x = product([("L", "normal", 2, 2), ("L", "normal", 1.5, 1.5),
                     ("L", "tiny", .5, .5), ("H", "normal", 0, 2), ("H", "tiny", 1, 3)])
        out = r.evaluate(x)
        self.assertAlmostEqual(cell(out, "total")["point"], 100/6)
        self.assertAlmostEqual(cell(out, "HL")["point"], 200/6)
        self.assertEqual(cell(out, "HL")["conditional_point"], 100)
        self.assertEqual(cell(out, "LH")["conditional_point"], -100)
        for key in ("LL", "HH"):
            self.assertEqual(cell(out, key)["point"], 0)
            self.assertEqual(cell(out, key)["strict_pp"], 0)
        self.assertIsNone(cell(out, "total")["drop_min"])
        json.dumps(out, allow_nan=False)

    def test_strict_tie_and_missing_support(self):
        x = product([("H", "tiny", 0, 1), ("H", "tiny", .5, np.nextafter(.5, 1.)),
                     ("H", "other", 1, .5), ("H", "normal", .5, .5)])
        out = r.evaluate(x)
        a = cell(out, "HH")
        self.assertEqual((a["rank_LW"], a["rank_TW"], a["rank_WT"]), (1, 1, 1))
        self.assertAlmostEqual(a["point"], 100/3)
        self.assertEqual(a["tie_pp"], 0)
        t = cell(out, "HH", "tiny")
        self.assertEqual((t["pairs"], t["strict_pp"], t["tie_pp"], t["point"]), (2, 50, 25, 75))
        self.assertEqual(cell(out, "HH", "tiny", 3)["point"], -75)
        self.assertEqual(cell(out, "HH", "tiny", 4)["point"], 75)
        self.assertEqual(cell(out, "LL")["point"], 0)
        self.assertIsNone(cell(out, "LL")["conditional_point"])
        self.assertEqual(cell(out, "LL")["conditional_valid"], 0)
        self.assertEqual(a["sparse"], 1)

    def test_product_macro_and_omission(self):
        good = product([("H", "other", 0, 2), ("H", "normal", 1, 1)])
        bad = product([("H", "tiny", 2, 1), ("H", "normal", 1, 1), ("H", "normal", 1, 1)], "b")
        out = r.evaluate(good + bad)
        total = cell(out, "total")
        self.assertEqual((total["point"], total["drop_min"], total["drop_max"]), (25, -50, 100))
        self.assertEqual(total["reversed_products"], 1)
        self.assertEqual(cell(out, "total", "tiny")["point"], -50)
        self.assertEqual(cell(out, "total", "tiny")["eligible"], 1)
        self.assertEqual(cell(out, "total", "tiny")["drop_valid"], 1)
        self.assertTrue(any(z["kind"] == "tiny" and z["product"] == "a" and z["point"] is None
                            for z in out["products"]))

    def test_independent_group_expansion(self):
        # Two H tiny from a shared group, one L tiny and two independent normal groups.
        x = product([("H", "tiny", -1, 1, "same"), ("H", "tiny", 0, 1, "same"),
                     ("L", "tiny", 1, 1), ("H", "normal", 0, 0), ("L", "normal", 1, 1)])
        hh = cell(r.evaluate(x[::-1]), "HH", "tiny")
        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
        # Normal stratum before tiny. Tiny single has group "a-2" before "a-same".
        normals, positives = [rng.integers(2, size=(2000, 2)) for _ in range(2)]
        all_draws, valid = [], []
        for neg, pos in zip(normals, positives):
            left = [x[i] for g in pos for i in ((2,) if g == 0 else (0, 1))]
            right = [x[i+3] for i in neg]
            diffs = []
            for a in left:
                for b in right:
                    if a["branch"] == b["branch"] == "H":
                        def win(k):
                            return int(a[k] > b[k]) + .5*int(a[k] == b[k])
                        diffs.append(win("short")-win("long"))
            all_draws.append(100*sum(diffs)/(len(left)*len(right)))
            if diffs:
                valid.append(100*sum(diffs)/len(diffs))
        self.assertEqual(hh["valid"], 2000)
        self.assertEqual(hh["conditional_valid"], len(valid))
        self.assertTrue(0 < len(valid) < 2000)
        for prefix, draws in (("", all_draws), ("conditional_", valid)):
            np.testing.assert_allclose([hh[prefix+k] for k in ("lo", "hi")], np.percentile(draws, [2.5, 97.5]))

    def test_exact_s109_and_d109j_checks(self):
        x = product([("H", "tiny", 0, 2), ("H", "other", .5, 0), ("L", "normal", .5, 0),
                     ("L", "other", 1, 1), ("H", "normal", 1, 0)])
        x += product([("L", "normal", 0, 0), ("L", "tiny", 0, -1), ("H", "normal", -1, 1),
                      ("H", "tiny", 1, .5), ("H", "tiny", 1, 0)], "b")
        out = r.evaluate(x)
        summary, details = paired_reference(x)
        checks = r._validate_score(out, summary, details)
        self.assertEqual(checks, dict(score_pairs=15, score_omissions=10))
        summary["pairs"][0]["macro_auroc"]["lo"] += .001
        with self.assertRaises(ValueError):
            r._validate_score(out, summary, details)
        counts = budget_value.evaluate(x, reps=8)["counts"]
        self.assertEqual(r._validate_support(x, counts), 12)
        row = next(c for c in counts if c["scope"] == "product" and c["branch"] == "H"
                   and c["action"] == "actual" and c["mode"] == "own")
        row["n"] += 1
        with self.assertRaises(ValueError):
            r._validate_support(x, counts)

    def test_invalid(self):
        x = product([("H", "tiny", 1, 2), ("L", "normal", 0, 0)])
        for fields in (dict(short=1), dict(ll=float("nan")), dict(branch="U"),
                       dict(group_id=x[-1]["group_id"]), dict(role="calibration")):
            with self.assertRaises(ValueError):
                r.evaluate([dict(x[0], **fields), *x[1:]])


if __name__ == "__main__":
    unittest.main()
