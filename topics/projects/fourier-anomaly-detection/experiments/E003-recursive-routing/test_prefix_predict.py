"""Synthetic D129 checks with explicit unordered pairs and intact group resampling."""
from fractions import Fraction
from itertools import combinations
import json
import unittest

import numpy as np

import paired
import prefix_predict as pp


def item(i, label, short, long, radius, *, product="a", branch="L", ds="s",
         group=None, tiny=False):
    prefix = f"{ds}-{product}-"
    return dict(dataset=ds, product=product, role="A", id=prefix+str(i),
                group_id=prefix+str(i if group is None else group),
                branch=branch, label=label, tiny=tiny, short=float(short), long=float(long),
                call_short=short > 0, call_long=long > 0, radius=float(radius), mean=-float(radius),
                shift=0., risk=float(i % 3))


def find(rows, **filters):
    result, = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return result


def direct(rows, outcome, condition, weights):
    """Reference using combinations of IDs, weighting one original edge at a time."""
    counts = np.zeros((4, 3, len(weights)), dtype=np.int64)
    def target(r):
        if outcome == "sensitivity":
            return abs(Fraction(r["short"])-Fraction(r["long"]))
        if r["call_long"] != r["call_short"]:
            return int(r["call_long"] == r["label"])
        return None
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a["branch"] != b["branch"] or a["group_id"] == b["group_id"]:
            continue
        if condition == "same_label" and a["label"] != b["label"]:
            continue
        left, right = target(a), target(b)
        if left is None or right is None or left == right:
            continue
        for k, signal in enumerate(("radius", "mean", "shift", "risk")):
            score = a[signal]-b[signal]
            category = 2 if score == 0 else 0 if (score > 0) == (left > right) else 1
            counts[k, category] += weights[:, i]*weights[:, j]
    return counts


def fixture():
    rows = []
    for ds in ("z", "d"):
        for product, factor in (("b", -1), ("a", 1)):
            for i in range(13 if ds=="z" else 11):
                y = int(i % 4 != 0)
                a, b = (i % 5)-2, ((3*i+1) % 7)-3
                rows.append(item(i, y, a, b, factor*(i%4), ds=ds, product=product,
                                 branch="H" if (i%3 == 2 or i == 0) else "L",
                                 tiny=bool(y and i%2), group=1 if i in (2,3) else i))
    return rows


class PrefixTest(unittest.TestCase):
    def test_hand_counts_and_direction(self):
        # A normal benefits when long removes a false alarm. The last image never flips.
        rows = [item(1,1,-1,1,2), item(2,1,1,-2,2), item(3,0,1,-1,1),
                item(4,0,-1,3,0), item(5,1,1,1,9,branch="H")]
        out = pp.evaluate(rows)
        cases = [("sensitivity", "all", 5, (1,3,1), .3),
                 ("sensitivity", "same_label", 5, (0,1,1), .25),
                 ("benefit", "all", 4, (2,1,1), .625),
                 ("benefit", "same_label", 4, (1,0,1), .75)]
        for outcome, condition, n, expected, prob in cases:
            key = dict(outcome=outcome, condition=condition)
            r = find(out["predict"], signal="radius", **key)
            self.assertEqual((r["n"], r["n_used"], r["pairs"]), (n, 4, sum(expected)))
            self.assertEqual((r["concordant"], r["discordant"], r["tie"]), expected)
            self.assertEqual(r["probability"], prob)
            self.assertEqual(r["strata"], 1 if condition == "all" else 2)
            self.assertEqual(r["products"], 1)
            self.assertEqual(find(out["predict"], signal="mean", **key)["probability"], 1-prob)
            self.assertEqual(find(out["predict"], signal="shift", **key)["probability"], .5)
        self.assertTrue(all(r["reversal"] is None for r in out["predict_omit"]))

    def test_all_draws_against_group_reference(self):
        rows = fixture()
        ticks = []
        out = pp.evaluate(reversed(rows), stop=lambda:ticks.append(1))
        self.assertEqual(tuple(out), pp.TABLES)
        self.assertEqual((len(out["predict"]), len(ticks)), (32,4))
        json.dumps(out, allow_nan=False)
        # Reproduce the sorted product RNG stream *before* filtering out unchanged cases.
        seed = np.random.SeedSequence(42).spawn(2)[0]
        actual_rng, ref_rng = np.random.default_rng(seed), np.random.default_rng(seed)
        keys = [(o,c) for o in pp.OUTCOMES for c in pp.CONDITIONS]
        for ds in ("d", "z"):
            refs = {}
            for product in ("a", "b"):
                part = sorted((r for r in rows if (r["dataset"],r["product"]) == (ds,product)),
                              key=lambda r:r["id"])
                w = paired.weights(part, ref_rng)[0][:2001]
                actual = pp._product(part, actual_rng, {"predict_strata":[]})
                for o,c in keys:
                    ref = refs[product,o,c] = direct(part,o,c,w)
                    np.testing.assert_array_equal(actual[o,c][1], ref)
            for o,c in keys:
                ref = refs["a",o,c]+refs["b",o,c]
                for signal,(win,loss,tie) in zip(pp.SIGNALS, ref):
                    key = dict(dataset=ds, outcome=o, condition=c, signal=signal)
                    row = find(out["predict"], **key)
                    total = win+loss+tie
                    self.assertEqual(row["pairs"], int(total[0]))
                    ok = total[1:] > 0
                    values = (win[1:][ok]+tie[1:][ok]/2)/total[1:][ok]
                    self.assertEqual(row["valid"], int(ok.sum()))
                    expected = np.percentile(values, [2.5,97.5]) if len(values) else [None,None]
                    self.assertEqual((row["lo"],row["hi"]), tuple(expected))
                    cells = [r for r in out["predict_strata"] if all(r[k] == v for k,v in key.items())]
                    for field in ("n","n_used","pairs","concordant","discordant","tie","strata"):
                        self.assertEqual(row[field], sum(r[field] for r in cells))
                    for omit,other in (("b","a"),("a","b")):
                        r = find(out["predict_omit"], removed=omit, **key)
                        counts = refs[other,o,c][pp.SIGNALS.index(signal),:,0]
                        self.assertEqual((r["concordant"], r["discordant"], r["tie"]), tuple(counts))
                        self.assertEqual(r["original"], row["probability"])

    def test_sparse_and_same_group(self):
        rows = [item(0,1,-1,3,2,group=0), item(1,1,2,-2,1,group=0), item(2,1,2,-3,0)]
        out = pp.evaluate(rows)
        key = dict(signal="radius", outcome="benefit", condition="all")
        row = find(out["predict"], **key)
        self.assertEqual((row["n"],row["n_used"],row["pairs"]), (3,2,1))
        self.assertEqual((row["same_group_pairs"],row["outcome_ties"]), (1,1))
        self.assertEqual((row["probability"], row["lo"], row["hi"]), (1.,1.,1.))
        draws = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0]).integers(2,size=(2000,2))
        self.assertEqual(row["valid"], int((draws[:,0]!=draws[:,1]).sum()))
        self.assertTrue(row["incomplete"] and row["degenerate"])
        none = pp.evaluate(rows[:2])
        self.assertTrue(all(r["pairs"] == r["valid"] == 0 and r["probability"] is None
                            and r["lo"] is None and r["hi"] is None for r in none["predict"]))

    def test_weighted_pool_and_reversal(self):
        rows = [item(0,1,-2,1,2), item(1,1,1,0,1), item(2,1,2,-2,1),
                item(0,0,2,-2,0,product="b"), item(1,0,-1,3,1,product="b")]
        out = pp.evaluate(rows)
        key = dict(signal="radius", outcome="benefit", condition="all")
        r = find(out["predict"], **key)
        self.assertEqual((r["pairs"],r["products"],r["probability"]), (3,2,2/3))
        self.assertTrue(find(out["predict_omit"], removed="a", **key)["reversal"])
        self.assertFalse(find(out["predict_omit"], removed="b", **key)["reversal"])

    def test_pair_block_boundary(self):
        rows = [item(i, 1, 0., i+1, i % 7) for i in range(34)]
        weights = np.array([[1]*34, [2,0]*17, [0,1,3,0]*8+[1,1]], np.int32)
        signals = np.array([[r[s] for s in pp.SIGNALS] for r in rows])
        j, i = np.triu_indices(len(rows), k=1)
        self.assertGreater(len(i), 512)
        ref = direct(rows, "sensitivity", "all", weights)
        np.testing.assert_array_equal(pp._counts(i, j, signals, weights.T), ref)

    def test_frozen_call_and_input_checks(self):
        x,y = item(1,0,-1,2,0),item(2,1,-2,1,0)
        for rows in ([], [x,x], [x,dict(y,role="calibration")], [x,dict(y,branch="none")],
                     [x,dict(y,product="b",group_id=x["group_id"])], [x,dict(y,risk=float("nan"))],
                     [x,dict(y,call_short=1)], [x,dict(y,short=2.)], [dict(x,tiny=True)]):
            with self.assertRaises(ValueError):
                pp.evaluate(rows)

    def test_exact_difference_and_tied_scores(self):
        # Both differences round to 1.0 if the subtraction is performed in double.
        x,y = item(0,0,0.,1.,2), item(1,1,2.**-90,1.,1)
        out = pp.evaluate([x,y])
        r = find(out["predict"], signal="radius", outcome="sensitivity", condition="all")
        self.assertEqual((r["n_used"],r["probability"]), (2,1.))


if __name__ == "__main__":
    unittest.main()
