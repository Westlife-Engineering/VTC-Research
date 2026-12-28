"""CPU-only checks with small counterexamples for DScale10b."""
import csv
import gzip
import json
import math
import os
from statistics import fmean
import unittest

import numpy as np

from lt import tilt_online as online


class Online(unittest.TestCase):
    def test_decomposition(self):
        # Two opposite weighting orders, with nonzero interaction.
        ce = np.array([[3., 2., 4.], [1., 4., 2.], [1., 5., 3.]])
        a = np.array([1, -1, 0])
        z = online.decomposition(ce, a)
        np.testing.assert_array_equal(z["W"], [3., -4.5, 0.])
        np.testing.assert_array_equal(z["D"], [2., -2., 2.])
        np.testing.assert_array_equal(z["W"], .5*((z["SS"]-z["SJ"])+(z["JS"]-z["JJ"])))
        np.testing.assert_array_equal(z["D"], .5*((z["SS"]-z["JS"])+(z["SJ"]-z["JJ"])))
        np.testing.assert_array_equal(z["W"]+z["D"], z["SS"]-z["JJ"])
        np.testing.assert_array_equal(z["D"], z["SU"]-z["JU"])
        with self.assertRaises(ValueError):
            online.decomposition(ce, np.array([1, 2, -1]))

    def test_weight_only(self):
        ce = np.array([[2., 4.]]*3)
        z = online.decomposition(ce, np.array([1, -1]))
        self.assertEqual(z["gap"].mean(), -1.5)
        self.assertEqual(z["abs_D"].sum(), 0.)

    def test_candidate_probabilities(self):
        ce = np.array([[0., 0., 1e4, 1e4, -np.log(.9), -np.log(.1), 1e-20]]*3)
        pos = np.array([True, False, True, False, True, False, False])
        got = online.probability(ce, pos)
        np.testing.assert_allclose(got, [[1., 0., 0., 1., .9, .9, 1e-20]]*3)
        for wrong in (np.nan, np.inf, -.01):
            ce[0, 0] = wrong
            with self.assertRaises(ValueError):
                online.probability(ce, pos)

    def test_previous_is_strict(self):
        # A changed item in the same batch cannot enter the current update history.
        a = np.array([1, 0, -1, 0, 0, 0, 0, 0, 1, -1, 0, 0])
        p = np.array([1, 1, 2, 3, 3, 2, 1, 1, 3, 4, 1, 3])
        scopes = online.history(a, p, batch=4)
        for name, expected in (
            ("neutral_prior_product", [5, 6, 7, 10]),
            ("neutral_no_prior_product", [1, 3, 4, 11]),
            ("neutral_prev_changed", [4, 5, 6, 7]),
            ("neutral_prev_neutral", [10, 11]),
            ("batch_neutral", [4, 5, 6, 7]),
        ):
            self.assertEqual(np.flatnonzero(scopes[name]).tolist(), expected)

    def test_cluster_weights_and_sparse_support(self):
        yes = np.array([[3., 5., 10.], [1., 1., 1.], [4., 4., 4.]])
        products, steps = np.array([0, 0, 1]), np.array([11, 11, 12])
        draws = np.array([[1, 1], [2, 0], [0, 2]])
        row = online.shift(yes, products >= 0, products, draws, steps)
        self.assertEqual(row["SJ"], 5.)
        self.assertEqual(row["product_mean_SJ"], 6.)
        self.assertAlmostEqual(row["SJ_lo"], 3.15)
        self.assertAlmostEqual(row["SJ_hi"], 8.85)
        self.assertEqual(row["valid"], 2)
        sparse = online.shift(yes, products == 0, products, draws, steps)
        self.assertEqual(sparse["valid"], 1)
        self.assertIsNone(sparse["SJ_lo"])
        none = online.shift(yes, products == 4, products, draws, steps)
        self.assertIsNone(none["SJ"])
        self.assertEqual(none["valid"], 0)

    def test_common_steps(self):
        # Step 10 has H only. Matched L-H changes are +3 and -1, with equal step weights.
        yes = np.array([[90., 4., 8., 9., 5., 4.], [0.]*6, [2.]*6])
        products = np.array([0, 0, 1, 2, 0, 3])
        steps = np.array([10, 11, 11, 11, 12, 12])
        draws = np.array([[1, 1, 1, 1], [0, 2, 2, 0], [2, 0, 2, 0], [0, 2, 0, 2]])
        def match(mask):
            return online.matched(yes, mask, products < 2, products, draws, steps)
        z = match(steps > 0)
        self.assertEqual((z["H_n"], z["L_n"], z["batches"], z["valid"]), (3, 2, 2, 2))
        self.assertEqual(z["SJ"], 1.)
        self.assertAlmostEqual(z["SJ_lo"], 1.1)
        self.assertAlmostEqual(z["SJ_hi"], 4.9)
        self.assertEqual(z["SU"]-z["JU"], z["SJ"])
        self.assertIsNone(match(steps == 10)["SJ"])
        self.assertIsNone(match(steps == 12)["SJ_lo"])

    def test_step_alignment_and_objective(self):
        weights = np.tile([1.75, .25]+[1.]*6, 96)
        ce = np.ones((768, 3))
        ce[0] += 8
        updates = [dict(step=i, ce=1., objective=1.) for i in range(577, 673)]
        updates[0].update(ce=2., objective=2.75)
        self.assertEqual(online.reconcile(ce, weights, updates, False)["objective"], 0.)
        with self.assertRaises(ValueError):
            online.reconcile(ce, weights[::-1], updates, False)
        with self.assertRaises(ValueError):
            online.reconcile(ce, weights, updates[::-1], True)


@unittest.skipUnless(os.getenv("TILT_ONLINE_VERIFY"), "requires accepted training logs and CPU tables")
class FromLogs(unittest.TestCase):
    """Recompute key results without the analysis functions. Training labels come from menu logs."""

    def test_scalar_replay(self):
        out = online.ROOT/"scores"/os.environ["TILT_ONLINE_VERIFY"]
        self.assertTrue(out.resolve() == out and out.parent == online.ROOT/"scores"
                        and out.name.startswith("dscale10b-online-"))
        index = json.loads((out/"summary.json").read_text())
        tables = {}
        for key in ("loss", "yes", "pairs"):
            for ext in ("", ".full"):
                path = out/f"tilt_online_{key}{ext}.csv"
                self.assertEqual(online.digest(path), index["outputs"][path.name])
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                if ext:
                    compact = tables[key]
                    self.assertGreater(len(rows), len(compact))
                    def signature(r):
                        return tuple(r[k] for k in ("arch", "first", "last", "field", "scope", "state", "group") if k in r)
                    lookup = {signature(r):r for r in rows}
                    self.assertEqual(len(lookup), len(rows))
                    for r in compact:
                        for column, val in r.items():
                            ref = lookup[signature(r)][column]
                            if val != ref:
                                self.assertAlmostEqual(float(val), float(ref), delta=5.01e-9)
                tables[key] = rows
        weights = online.EXP/"results/tilt_weights.csv"
        self.assertEqual(online.digest(weights),
                         "5d17f0f06e6224199dc1ddd695fc03c06b0c448c2cbd163de72f559a65855e56")
        with weights.open() as f:
            group = {r["product"]:r["group"] for r in csv.DictReader(f)}
        path = online.ROOT/"scores/dscale10-training/summary.json"
        self.assertEqual(online.digest(path), online.SUMMARY)
        reports = json.loads(path.read_text())["reports"]

        for arch in ("m512", "t320"):
            s, j = (reports[f"DScale10-{name}-{arch}"] for name in ("soften", "sharpen"))
            def logs(r, name):
                with gzip.open(online.ROOT/"runs"/r["run"]/name, "rt") as stream:
                    return list(map(json.loads, stream.readlines()[-768:]))
            events = [logs(r, "inputs.jsonl.gz") for r in (s["saved"], j["saved"], s["control"])]
            menus = logs(s["control"], "candidates.jsonl.gz")
            for row in tables["loss"]:
                if row["arch"] != arch:
                    continue
                ids = [i for i, e in enumerate(events[0])
                       if int(row["first"]) <= 1+e["step"] <= int(row["last"])
                       and (row["scope"] == "all" or e["weight"] ==
                            {"neutral":1., "S_up":1.75, "S_down":.25}[row["scope"]])]
                self.assertEqual(len(ids), int(row["n"]))
                fields = {"mean":[0,1,2], "vis":[0], "type":[1], "loc":[2]}[row["field"]]
                def mean(model, scoring):
                    return fmean(events[model][i]["ce"][k]*events[scoring][i].get("weight", 1.)
                                 for i in ids for k in fields)
                ss, sj, js, jj = [mean(*v) for v in [(0,0), (0,1), (1,0), (1,1)]]
                for key, expected in dict(SS=ss, SJ=sj, JS=js, JJ=jj, U=mean(2,2),
                                          W=(ss-sj+js-jj)/2, D=(ss-js+sj-jj)/2).items():
                    self.assertAlmostEqual(float(row[key]), expected, places=12)

            selected = {}
            for i, m in enumerate(menus):
                e = events[0][i]
                if e["step"] < 624 or e["weight"] != 1:
                    continue
                q = m["candidates"][0]
                positive = q["options"][q["target"]] == "Yes"
                p = e["view_id"].split("/")[0]
                y = [math.exp(-arm[i]["ce"][0]) for arm in events]
                score = [100*(v if positive else 1-v) for v in y]
                key = group[p], "visible" if positive else "negative"
                selected.setdefault(key, []).append((e["step"], p, score))

            def late(r):
                return r["arch"] == arch and r["scope"] == "neutral" and r["first"] == "625" and r["last"] == "672"
            for (g, state), values in selected.items():
                row, = [r for r in tables["yes"] if late(r) and r["group"] == g and r["state"] == state]
                self.assertEqual(len(values), int(row["n"]))
                for k, label in enumerate(("S", "J", "U")):
                    self.assertAlmostEqual(fmean(z[k] for _, _, z in values), float(row[label]), places=11)
            for state in ("visible", "negative"):
                row, = [r for r in tables["pairs"] if late(r) and r["state"] == state]
                contrast = []
                for step in range(624, 672):
                    by_group = [[z[0]-z[1] for t, _, z in selected[g, state] if t == step] for g in "LH"]
                    if all(by_group):
                        contrast.append(fmean(by_group[0])-fmean(by_group[1]))
                self.assertEqual(len(contrast), int(row["batches"]))
                self.assertAlmostEqual(fmean(contrast), float(row["SJ"]), places=11)


if __name__ == "__main__":
    unittest.main()
