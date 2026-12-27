"""Pure CPU synthetic checks. No image, model, existing run or B manifest is read."""
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import paired as p


def sample(i, g, kind, ds="one", product="p", role="A"):
    return dict(id=i, group_id=g, image="/synthetic/"+i, label=int(kind != "n"), tiny=kind == "t",
                dataset=ds, product=product, role=role)


def fixture():
    evaluation = [sample(f"x{i}", g, kind) for i, (g, kind) in enumerate(zip("aabccdd", "ttntntn"))]
    calibration = [sample(f"c{i}", "c"+str(max(i, 1)), "n", role="calibration") for i in range(21)]
    return evaluation, calibration


class BootstrapTest(unittest.TestCase):
    def test_reference(self):
        rows, cal = fixture()
        # Include repeated groups, mixed groups, tie scores, threshold equality and
        # nonconstant calibration group sizes. Check each draw against explicit expansion.
        sx = [[17, 19, 17, 20, 19, 22, 17], [21, 18, 16, 17, 20, 18, 18]]
        sc = [list(range(21)), list(reversed(range(21)))]
        pred = {}
        for j, a in enumerate(("a", "b")):
            pred[a] = {r["id"]: (s, "x", int(i%2), 1, 1)
                       for i, (r, s) in enumerate(zip(rows, sx[j]))}
            pred[a].update({r["id"]: s for r, s in zip(cal, sc[j])})
        rng = lambda x: np.random.default_rng(x)
        data = p.per_product(rows, cal, pred, [("a", "b")], rng(21), rng(22))
        v = 100*p.divide(data["counts"], data["den"])
        w = p.weights(rows, rng(21))[0]
        wc = p.weights(cal, rng(22))[0]
        self.assertTrue((w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all())
        self.assertTrue((w[:p.BASE, 3]+w[:p.BASE, 5] == 2).all())
        self.assertGreater(len(set(wc.sum(1))), 1)
        for rep in range(len(v)):
            ex = list(np.repeat(range(len(rows)), w[rep if rep < len(w) else 0]))
            cx = list(np.repeat(range(len(cal)), wc[rep if rep < p.BASE else max(0, rep-len(w)+p.BASE)
                                                     if rep >= len(w) else 0]))
            pos = [i for i in ex if rows[i]["label"]]
            neg = [i for i in ex if not rows[i]["label"]]
            for j, a in enumerate(("a", "b")):
                t = sorted(sc[j][i] for i in cx)[math.ceil(0.95*len(cx))-1]
                self.assertEqual(data["thresholds"][a][rep], t)
                for k, ids in enumerate([pos, pos, neg]):
                    actual = sum(sx[j][i] > t for i in ids)
                    self.assertAlmostEqual(v[rep, j, k], 100*actual/len(ids))
                    if j == 1:
                        fixed = sum(sx[0][i] > t for i in ids)
                        self.assertAlmostEqual(v[rep, 2, k], 100*fixed/len(ids))
                wins = sum((sx[j][i] > sx[j][k]) + .5*(sx[j][i] == sx[j][k])
                           for i in pos for k in neg)
                self.assertAlmostEqual(v[rep, j, 3], 100*wins/(len(pos)*len(neg)))

    def test_paired_latency(self):
        rows, _ = fixture()
        w, _, _ = p.weights(rows, np.random.default_rng(42), True)
        ms = np.arange(1, 2*len(rows)+1, dtype=float)**2
        actual = p.quantiles(ms, w)
        for i in range(len(w)):
            v = np.repeat(ms, w[i].repeat(2))
            median, tail = np.percentile(v, [50, 95])
            self.assertAlmostEqual(actual["p50"][i], median)
            self.assertAlmostEqual(actual["p95"][i], tail)

    def test_edge(self):
        w = np.ones((2, 3), int)
        w[1] = 0
        au, ok = p.auc(np.ones(3), np.ones(3, bool), w)
        self.assertTrue(np.isnan(au).all() and not ok.any())
        self.assertTrue(np.isnan(p.thresholds(np.arange(3), w)[1]))
        self.assertIsNone(p.interval(au)["point"])
        self.assertEqual(p.interval(au)["valid"], 0)
        v = np.zeros(p.BASE+2)
        v[-1] = 1.01
        guards = p.guard(v, "fpr", 2, dict(images=100, step_pp=1))
        self.assertIn("delete_group_unstable", guards["flags"])
        self.assertIn("degenerate_or_incomplete_ci", guards["flags"])


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.arms = ["a", "b", "c", "d"]
        self.d = dict(arms=self.arms, pairs=[["d", "a"]], factorials=dict(rg=self.arms))
        self.rows, self.cal, self.pred, self.lat = [], [], [], []
        for ds, prod in [("one", "p"), ("one", "q"), ("two", "p")]:
            for j, kind in enumerate("nttocc" if prod == "p" else "nocc"):
                i = f"{ds}{prod}{j}"
                role = "calibration" if kind == "c" else "A"
                m = sample(i, i, "n" if kind == "c" else kind, ds, prod, role)
                (self.rows if role == "A" else self.cal).append(m)
                for k, a in enumerate(self.arms):
                    alarm = [(0, 1, 0, 0), (0, 1, 1, 1), (0, 0, 0, 0), (1, 0, 1, 1)][k]
                    self.pred.append(dict(id=i, arm=a, score=0 if kind == "c" else alarm[3 if kind == "o" else j],
                        selected=list(range(k, 72+k)), branch=a, hit=k%2 if m["label"] else None,
                        defect=1 if m["label"] else None))
                if role == "A":
                    for j in (0, 1):
                        for a in (["a", "d"] if j == 0 else ["d", "a"]):
                            self.lat.append(dict(id=i, arm=a, pass_id=j, ms=(1+j)*(1 if a == "a" else 2),
                                                 peak_bytes=11, bank_bytes=3, all_products_bytes=20))
        self.save("rows", self.rows)
        self.save("cal", self.cal)
        self.save("pred", self.pred[::-1])
        self.save("lat", self.lat)
        (self.root/"design").write_text(json.dumps(self.d))

    def save(self, name, data):
        (self.root/name).write_text("".join(json.dumps(x)+"\n" for x in data))

    def score(self, extra=False, out="out"):
        args = ["--"+k+"="+str(self.root/v) for k, v in [
            ("design", "design"), ("eval", "rows"), ("cal", "cal"), ("pred", "pred"),
            ("timing", "lat"), ("timing-manifest", "rows"), ("out", out)]]
        p.main(args + (["--allow-extra-arms"] if extra else []))
        return json.loads((self.root/out/"summary.json").read_text())

    def test_pipeline(self):
        s = self.score()
        self.assertTrue((self.root/"out/audit.json").exists())
        self.assertTrue((self.root/"out/cases.jsonl").read_text())
        self.assertEqual(s["pairs"][0]["transitions"]["tiny_recall"], dict(rescued=1, lost=1, n=2))
        self.assertEqual(s["pairs"][0]["transitions"]["fpr"], dict(rescued=0, lost=2, n=2))
        self.assertAlmostEqual(s["pairs"][0]["recall"]["point"], 100/4+100/4)
        self.assertEqual(s["effects"][0]["tiny_recall"]["point"], 50)
        self.assertEqual(s["effects"][2]["tiny_recall"]["point"], 0)
        self.assertEqual(s["pairs"][-1]["dataset"], "equal")
        self.assertAlmostEqual(s["pairs"][-1]["recall"]["point"], (50+100/3)/2)
        self.assertEqual(s["timing"][0]["transfer_peak_bytes"], 3)
        self.assertEqual(s["timing"][0]["resident_bytes"], 20)
        self.assertEqual(s["ratios"][-1]["dataset"], "mixed")
        self.assertEqual(s["ratios"][-1]["p95"]["lo"], 2)
        detail = json.loads((self.root/"out/details.json").read_text())
        q = detail["products"][1]["quality"][0]
        self.assertEqual(q["tiny_recall"], dict(point=None, lo=None, hi=None, valid=0))
        self.assertEqual(len(detail["leave_product"]), 2)
        self.save("pred", self.pred)
        self.assertEqual(s, self.score(out="reordered"))

    def test_wrong_host_bytes(self):
        for invalid in [2, 21]:
            self.save("lat", [{**self.lat[0],"all_products_bytes":invalid}]+self.lat[1:])
            with self.assertRaises(ValueError):
                self.score(out=f"wrong-{invalid}")

    def test_invalid(self):
        ids = p.manifests(self.root/"rows", self.root/"cal")
        for rows in (self.pred[:-1], self.pred + self.pred[:1]):
            self.save("bad", rows)
            with self.assertRaises(ValueError):
                p.predictions(ids, self.d, [self.root/"bad"], False)
        for change in (dict(id="unknown"), dict(score=float("nan")), dict(label=1),
                       dict(selected=[3]*72), dict(hit=1, defect=1)):
            self.save("bad", [dict(self.pred[0], **change), *self.pred[1:]])
            with self.assertRaises(ValueError):
                p.predictions(ids, self.d, [self.root/"bad"], True)
        self.save("bad", [dict(self.cal[0], group_id=self.rows[0]["group_id"]), *self.cal[1:]])
        with self.assertRaises(ValueError):
            p.manifests(self.root/"rows", self.root/"bad")
        self.save("bad", [*self.lat[:2], *self.lat[2:4][::-1], *self.lat[4:]])
        with self.assertRaises(ValueError):
            p.timing_data(ids, self.d, self.root/"rows", [self.root/"bad"])

    def test_extra(self):
        self.save("pred", self.pred + [dict(self.pred[0], arm="extra")])
        with self.assertRaises(ValueError):
            self.score()
        self.assertEqual(self.score(True)["ignored_prediction_rows"], dict(extra=1))


@unittest.skipUnless(os.getenv("PAIR_STRESS") == "1", "optional full-size synthetic fixture")
class ScaleTest(unittest.TestCase):
    def test_scale(self):
        arms = list("abcdefghij")
        d = dict(arms=arms, pairs=[[a, b] for a in arms[4:] for b in arms[:4]],
                 factorials=dict(first=arms[:4]))
        rng = random.Random(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"design").write_text(json.dumps(d))
            selections = [list(range(j, j+192)) for j in range(len(arms))]
            with (root/"pred").open("w") as pred:
                for role, n in [("A", 2381), ("calibration", 9840)]:
                    with (root/role).open("w") as f:
                        for j in range(n):
                            i = f"{role}_{j}"
                            kind = "n" if role == "calibration" else "ton"[j//27 % 3]
                            m = sample(i, i, kind, str(j % 27 < 12), str(j % 27), role)
                            f.write(json.dumps(m)+"\n")
                            for a, sel in zip(arms, selections):
                                row = dict(id=i, arm=a, score=rng.random(), branch=a, selected=sel,
                                           hit=rng.randrange(2) if m["label"] else None,
                                           defect=1 if m["label"] else None)
                                pred.write(json.dumps(row)+"\n")
            p.main([f"--{key}={root/name}" for key, name in [
                ("design", "design"), ("eval", "A"), ("cal", "calibration"),
                ("pred", "pred"), ("out", "out")]])
            summary = json.loads((root/"out"/"summary.json").read_text())
            self.assertEqual(len(summary["pairs"]), 3*len(d["pairs"]))
            self.assertTrue(all(r["tiny_recall"]["valid"] == 2000 for r in summary["pairs"]))


if __name__ == "__main__":
    unittest.main()

