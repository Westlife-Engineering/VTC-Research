"""Synthetic D125 tests. No use of study registration, manifests or execution paths."""
from fractions import Fraction
import json
import unittest

import numpy as np

import budget_scale as s
import budget_rank
from test_budget_rank import product, paired_reference


def find(rows, **fields):
    row, = (r for r in rows if all(r[k] == v for k, v in fields.items()))
    return row


def reference(a, cal, wa, wc):
    """Explicit repeated samples and exact rational numbers, independent of score ticks."""
    c = [x for x, n in zip(cal, wc) for _ in range(n)]
    x = [row for row, n in zip(a, wa) for _ in range(n)]
    diffs = [Fraction(float(i["short"]))-Fraction(float(i["long"])) for i in c if i["branch"] == "H"]
    mu = sum(diffs, Fraction())/len(diffs) if diffs else Fraction()

    def score(i, j):
        y, z = map(lambda k: Fraction(float(i[k])), ("long", "short"))
        return (y, y+mu, z-mu, z)[j] if i["branch"] == "H" else y

    cuts = [sorted(score(i, j) for i in c)[len(c)-1-len(c)//20] for j in range(4)]
    counts = np.zeros((2, 9, 4), int)
    wins = np.zeros((2, 5, 4), int)
    for j in range(4):
        for row in x:
            for k, t in enumerate((cuts[j], cuts[0])):
                if score(row, j) <= t:
                    continue
                for block in (0, 3 if row["branch"] == "L" else 6):
                    counts[k, block, j] += row["tiny"]
                    counts[k, block+1, j] += row["label"]
                    counts[k, block+2, j] += int(not row["label"])
        for pos in (r for r in x if r["label"]):
            for neg in (r for r in x if not r["label"]):
                p, q = score(pos, j), score(neg, j)
                v = int(p > q)+int(p >= q)
                cell = budget_rank.CELLS.index(pos["branch"]+neg["branch"])
                for k in range(1+int(pos["tiny"])):
                    wins[k, 0, j] += v
                    wins[k, cell, j] += v
    return counts, wins, mu


class TestBudgetScale(unittest.TestCase):
    def test_integer_order_and_exact_weighted_corners(self):
        # H+0 shifted by exactly 1/3 beats the FP64 approximation of 1/3.
        for tiny in (0., np.nextafter(0., 1.)):
            items = product([("H", "tiny", 0., tiny), ("L", "normal", 1/3, 1/3),
                             ("H", "other", tiny, tiny), ("H", "normal", 0., 0.),
                             ("L", "tiny", 1., 1.), ("H", "cal", 0., 0., "g"),
                             ("H", "cal", 0., 0., "g"), ("H", "cal", 0., 1.)])
            a, cal = items[:5], items[5:]
            w = np.array([[1]*5, [1, 2, 1, 2, 0], [2, 0, 1, 1, 1], [1]*5], np.int32)
            wc = np.array([[1]*4, [2, 2, 0, 1], [0, 0, 1, 2], [0, 0, 0, 3]], np.int32)
            tables = {k: [] for k in s.TABLES}
            obj = s._product(dict(dataset="toy", product="a"), a, cal, w, wc, tables)
            for i in range(len(w)):
                counts, wins, mu = reference(a, cal, w[i], wc[i])
                np.testing.assert_array_equal(obj["counts"][i], counts)
                np.testing.assert_array_equal(obj["wins"][i], wins)
                if i == 0:
                    self.assertEqual(mu, Fraction(1, 3))
                    self.assertEqual(obj["wins"][0, 1, 3, 1], 2)
            self.assertEqual(tables["fits"][0]["empty_draws"], 1)

    def test_known_translation_and_threshold_reaction(self):
        items = product([("H", "cal", 1, 3), ("H", "normal", 0, 2),
                         ("H", "tiny", .5, 2.5), ("L", "other", 2, 2), ("L", "normal", 2, 2)])
        out = s.evaluate(items)
        json.dumps(out, allow_nan=False)
        fit, = out["fits"]
        self.assertEqual((fit["delta"], fit["cut_parent"], fit["cut_shift"], fit["cut_actual"]), (2, 1, 3, 3))
        self.assertTrue(0 < fit["empty_draws"] < 2000)
        for row in out["task"] + out["rank"]:
            self.assertEqual(row["parent"], row["centered"])
            self.assertEqual(row["actual"], row["shift"])
        l = find(out["task"], branch="L", endpoint="fpr", policy="own")
        self.assertEqual((l["actual_rescued"], l["shift_same_rescued"], l["centered_same_rescued"]), (1, 1, 0))
        fixed = find(out["task"], branch="H", endpoint="fpr", policy="fixed")
        self.assertEqual(fixed["actual_lost"], 1)
        # The only H normal may also be absent from an A resample. Require both supports.
        ra, rc = map(np.random.default_rng, np.random.SeedSequence(s.p.SEED).spawn(2))
        valid = []
        for role, rng in (("A", ra), ("calibration", rc)):
            items_role = [x for x in items if x["role"] == role]
            freq = s.p.weights(items_role, rng)[0][1:s.p.BASE]
            idx, = [i for i,x in enumerate(items_role) if x["branch"] == "H" and not x["label"]]
            valid.append(freq[:, idx] > 0)
        self.assertEqual(int(valid[1].sum()), 2000-fit["empty_draws"])
        self.assertEqual(fixed["supported_residual_valid"], int(np.logical_and(*valid).sum()))
        self.assertEqual(find(out["task"], branch="L", endpoint="recall", policy="fixed")["actual_delta"], 0)
        self.assertEqual(find(out["task"], branch="L", endpoint="recall", policy="own")["actual_delta"], -100)

    def test_no_h_calibration(self):
        out = s.evaluate(product([("H", "tiny", 0, 1), ("H", "normal", 1, 0)]))
        fit, = out["fits"]
        self.assertIsNone(fit["delta"])
        self.assertFalse(fit["supported"])
        self.assertEqual((fit["applied_delta"], fit["empty_draws"]), (0, 2000))
        row = find(out["rank"], kind="tiny", cell="HH")
        self.assertEqual((row["shift_delta"], row["actual_delta"], row["centered_delta"]), (0, 100, 100))
        self.assertEqual(row["supported_residual_valid"], 0)
        self.assertIsNone(row["supported_residual_lo"])
        self.assertIsNone(find(out["task"], branch="L", endpoint="fpr", policy="fixed")["parent"])

    def test_expanded_multiplicity_and_threshold_ties(self):
        # Cross a 20-sample rank boundary without moving the scores.
        cal = np.array([[0, 2, 3], [0, 2, 3], [0, 2, 2]])
        wc = np.array([[17, 1, 1], [18, 1, 1], [18, 1, 1]])
        np.testing.assert_array_equal(s._threshold(cal, wc), [3, 2, 2])

    def test_parent_alignment_and_corruption(self):
        x = product([("L", "normal", 1, 1), ("H", "tiny", 1, 1.5), ("H", "other", 2, 4),
                     ("H", "normal", 0, 1), ("H", "cal", 1, 3)])
        x += product([("L", "tiny", 1, 3), ("H", "normal", 0, 2), ("H", "cal", 0, 2),
                      ("H", "tiny", 1, 0, "g"), ("H", "tiny", 0, 1, "g")], "b")
        summary, details = paired_reference(x)
        truth = budget_rank.evaluate(x)["compact"]
        out = s.evaluate(x[::-1])
        self.assertEqual(s.validate(out, summary, details, truth), dict(rank=10, products=2, endpoints=6))
        truth[0]["lo"] += .01
        with self.assertRaises(ValueError):
            s.validate(out, summary, details, truth)
        with self.assertRaises(ValueError):
            s.evaluate([dict(x[0], short=42), *x[1:]])


if __name__ == "__main__":
    unittest.main()
