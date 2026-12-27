"""Tiny CPU-only examples with known potential outcomes and mixed-size groups."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import offsets as o
import paired as p


def fixture():
    cal_groups = ["a", "a", "b", "c", "d"]
    cs = np.array([[4, 0, 5, 1, 2], [8, 1, -1, 3, 0], [3, 2, 0, 0, 6],
                   [-4, 0, 0, 3, 0], [0, 4, 3, 3, 0]], float)
    cr = np.array([[0, 1, 1], [1, 0, 1], [2, 1, 1], [0, 2, 1], [2, 2, 1]])
    x = np.array([[9, 1, 2, 2, 2], [-2, 10, 1, 2, 2], [3, 4, 1, 2, 2],
                  [9, 1, 1, 1, 1], [0, 0, 8, 2, 2]], float)
    xr = np.array([[0, 1, 1], [0, 1, 1], [1, 1, 1], [0, 2, 1], [2, 0, 1]])
    return (x, xr), (cs, cr), cal_groups


def row(i, role, g, product="p"):
    return dict(id=i, dataset="sim", product=product, group_id=g, role=role,
                image="/synthetic/"+i, sha256=i, label=int(i in ("x0", "x1", "x2")),
                tiny=i in ("x0", "x1"))


class EstimatorTests(unittest.TestCase):
    def test_weighted_refit_vs_expanded(self):
        (x, xr), (c, cr), groups = fixture()
        cal = [row("c"+str(i), "calibration", g) for i, g in enumerate(groups)]
        wc = p.weights(cal, np.random.default_rng(42))[0][:p.BASE]
        fitted = o.fit(c, groups, wc)
        result = o.infer((x, xr), (c, cr), fitted, wc, o.PAIRS[0])
        valid = 0
        for rep, weights in enumerate(wc):
            draw = list(np.repeat(range(len(c)), weights))
            # Compute each matched gap afresh, averaging over explicitly repeated rows.
            def scores(values, routes, i, pool):
                a, b = routes[i, :2]
                source, actual = values[i, b], values[i, a]
                shift = sum(c[k, a]-c[k, b] for k in pool)/len(pool) if pool else math.nan
                return source, actual, source+shift, actual-shift

            fit_rows = [scores(c, cr, i, [k for k in draw if groups[k] != groups[i]]) for i in draw]
            cuts = [sorted(col)[math.ceil(.95*len(col))-1] for col in zip(*fit_rows)]
            for v, cut in enumerate(cuts):
                if math.isnan(cut):
                    self.assertTrue(np.isnan(result["cuts"][0, v, rep]))
                else:
                    self.assertAlmostEqual(result["cuts"][0, v, rep], cut)
                self.assertEqual(result["cuts"][1, v, rep], cuts[0])
            for i in range(len(x)):
                for v, score in enumerate(scores(x, xr, i, draw)):
                    self.assertEqual(result["calls"][0, v, rep, i], score > cuts[v])
                    self.assertEqual(result["calls"][1, v, rep, i], score > cuts[0])
            valid += int(math.isfinite(cuts[2]))
        self.assertLess(valid, p.REPS+1)
        self.assertEqual(o.interval(result["cuts"][0, 2])["valid"], valid-1)

    def test_constant_shift(self):
        (x, xr), (c, cr), groups = fixture()
        for z in (x, c):
            z[:] = z[:, 1:2] + np.array([8, 0, -3, 2, 1])
        wc = np.ones((2, len(c)), int)
        data = o.fit(c, groups, wc)
        for pair in o.PAIRS:
            r = o.infer((x, xr), (c, cr), data, wc, pair)
            for key in ("calls", "cuts"):
                np.testing.assert_array_equal(r[key][:, 0], r[key][:, 3])
                np.testing.assert_array_equal(r[key][:, 1], r[key][:, 2])
        with self.assertRaises(ValueError):
            o.fit(c, ["one"]*len(c), wc)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        eval_data, cal_data, groups = fixture()
        self.samples, self.pred = {}, []
        for role, data in (("A", eval_data), ("calibration", cal_data)):
            scores, routes = data
            for i in range(len(scores)):
                sid = ("x" if role == "A" else "c")+str(i)
                self.samples[sid] = row(sid, role, sid if role == "A" else groups[i])
                for arm, action in zip(o.ACTIONS+o.ROUTERS, [*range(5), *routes[i, :2]]):
                    ids = list(range(int(action), 192+int(action)))
                    self.pred.append(dict(id=sid, arm=arm, role=role, sha256=sid,
                        action=o.ACTIONS[action], branch=o.BRANCH[action] if arm in o.ROUTERS else "single",
                        score=scores[i, action], yes=scores[i, action], no=0., k=192, n=576, grid=[24,24],
                        selected=ids, order=ids[::-1], ids_hash="i", mask_hash="m", position_hash_full="p",
                        visual_hash="v", position_hash=str(action), hit=None, defect=None))
            self.save(role, [r for r in self.samples.values() if r["role"] == role])
        self.save("pred", self.pred[::-1])

    def save(self, name, records):
        (self.root/name).write_text("".join(json.dumps(r)+"\n" for r in records))

    def test_pipeline(self):
        o.main([f"--{k}={self.root/v}" for k, v in
                [("eval", "A"), ("cal", "calibration"), ("pred", "pred"), ("out", "out")]])
        out = self.root/"out"
        self.assertTrue((out/"audit.json").exists())
        self.assertTrue((out/"cases.jsonl").read_text())
        result = json.loads((out/"summary.json").read_text())
        self.assertEqual(len(result["comparisons"]), 18)
        s = result["switches"][0]
        self.assertEqual(s["tiny_recall"]["actions"]["count"], 2)
        self.assertEqual(s["tiny_recall"]["branches"]["count"], 0)
        self.assertEqual(s["recall"]["actions"]["count"], 2)
        self.assertEqual(result["comparisons"][0]["transitions"]["tiny_recall"]["rescued"], 1)
        self.assertEqual(result["comparisons"][0]["transitions"]["tiny_recall"]["lost"], 1)
        import os
        # Exact real/fixed-parent intervals should reproduce the frozen paired scorer.
        d = dict(arms=list(o.ROUTERS), pairs=[list(o.PAIRS[0])])
        old, _, _ = p.predictions(self.samples, d, [self.root/"pred"], True)
        with open(os.devnull, "w") as sink:
            paired, _ = p.quality(self.samples, old, d, sink)
        for i, threshold in enumerate(("recalibrated", "fixed_parent")):
            source = paired["pairs"][0]
            if i:
                source = source["fixed_threshold"]
            target = result["comparisons"][3*i]
            self.assertEqual(target["threshold"], threshold)
            for name in o.ENDPOINTS:
                np.testing.assert_allclose(list(target[name].values()), list(source[name].values()))

    def test_wrong_route_or_identity(self):
        for edit in (dict(score=2, yes=2), dict(action=o.ACTIONS[4]), dict(k=72),
                     dict(position_hash="drift"), dict(visual_hash="drift"), dict(sha256="drift")):
            wrong = [*self.pred]
            wrong[5] = dict(wrong[5], **edit)
            self.save("bad", wrong)
            with self.assertRaises(ValueError):
                o.read_predictions(self.samples, [self.root/"bad"])


if __name__ == "__main__":
    unittest.main()

