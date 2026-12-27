"""Synthetic D115j examples, including an independent paired.quality comparison."""
from copy import deepcopy
from io import StringIO
import json
import unittest

import numpy as np

import angular_stats as s
import paired


OUT = "a115_A_out"
BASE = "A192"


def item(product, i, kind, x=0., change=0., *, group=None, dataset="D"):
    role = "calibration" if kind == "cal" else "A"
    prefix = f"{dataset}-{product}-{role}"
    scores = dict.fromkeys(s.ALL, float(x))
    scores[OUT] += change
    return dict(dataset=dataset, product=product, id=f"{prefix}-{i:03d}", role=role,
                group_id=f"{prefix}-{i if group is None else group:03d}",
                label=int(kind in ("tiny", "other")), tiny=kind == "tiny", scores=scores)


def find(out, table, kind="tiny", **keys):
    criteria = dict(candidate=OUT, reference=BASE, kind=kind, **keys)
    row, = [r for r in out[table] if all(r[k] == v for k, v in criteria.items())]
    return row


def series(dataset, product, offset):
    # Mixed groups retain both tags. Calibration group sizes also vary.
    rows = [item(product, i, "cal", i-19, group=i//2, dataset=dataset) for i in range(21)]
    for i, (kind, g) in enumerate(zip(("tiny", "normal", "normal", "tiny", "other", "other", "tiny", "tiny"),
                                      (0, 0, 1, 1, 2, 3, 4, 5), strict=True)):
        rows.append(item(product, i, kind, i%3-1, group=g, dataset=dataset))
    for i, r in enumerate(rows):
        for j, a in enumerate(s.ARMS):
            r["scores"][a] += ((i*(j+1)+offset+j) % 7 - 3)/2.
    return rows


class Angular(unittest.TestCase):
    def test_translation_and_strict_cuts(self):
        rows = [item("p", i, "cal", 0., 2.) for i in range(20)]
        rows += [item("p", j, kind, -(j%2), 2.)
                 for j, kind in enumerate(("tiny", "tiny", "normal", "normal", "other"))]
        before = deepcopy(rows)
        out = s.analyze(rows, reps=17)
        self.assertEqual(tuple(out), s.TABLES)
        self.assertEqual(rows, before)
        self.assertEqual(out, s.analyze(rows[::-1], reps=17))
        json.dumps(out, allow_nan=False)
        raw = find(out, "raw")
        self.assertEqual((raw["defect_change"], raw["normal_change"], raw["point"]), (2., 2., 0.))
        self.assertEqual((raw["lo"], raw["hi"], raw["valid"]), (0., 0., 17))
        tiny = find(out, "alarms")
        self.assertEqual((tiny["ref_hits"], tiny["fixed_hits"], tiny["own_hits"]), (0, 2, 0))
        self.assertEqual((tiny["point"], tiny["fixed"], tiny["cal_pp"]), (0., 100., -100.))
        self.assertEqual((tiny["fixed_rescued"], tiny["cal_lost"]), (2, 2))
        normal = find(out, "alarms", "normal")
        self.assertEqual((normal["fixed_lost"], normal["cal_rescued"], normal["rescued"]), (2, 2, 0))
        self.assertTrue(all(r["cal_ties"] == 20 and r["cal_fp"] == 0 for r in out["cuts"]))

    def test_larger_separation_can_lose_alarms(self):
        rows = [item("p", 0, "cal", 0., 4.), item("p", 0, "tiny", 1., 2.),
                item("p", 1, "normal", -1.)]
        out = s.analyze(rows, reps=7)
        self.assertEqual(find(out, "raw")["point"], 2.)
        row = find(out, "alarms")
        self.assertEqual((row["point"], row["fixed"], row["lost"]), (-100., 0., 1))
        self.assertIsNone(find(out, "raw", "other")["point"])
        self.assertEqual(find(out, "alarms", "other")["valid"], 0)
        self.assertIsNone(find(out, "leave_one", omitted="p")["reversed"])

    def test_common_support_and_omission(self):
        rows = [item(p, 0, "cal") for p in ("a", "b", "c", "d")]
        rows += [item("a", 0, "tiny", change=4.), item("a", 1, "normal", change=1.),
                 item("b", 6, "normal"), item("c", 0, "tiny", change=-100.),
                 item("d", 0, "normal", change=30.), item("d", 1, "other", change=33.)]
        rows += [item("b", i, "tiny", change=-1.) for i in range(6)]
        out = s.analyze(rows, reps=21)
        raw = find(out, "raw")
        self.assertEqual((raw["products"], raw["common"], raw["n"], raw["normal"]), (4, 2, 7, 2))
        self.assertEqual((raw["point"], raw["lo"], raw["hi"]), (1., 1., 1.))
        self.assertEqual(find(out, "alarms")["n"], 8)
        self.assertEqual(find(out, "raw", "other")["point"], 3.)
        self.assertEqual(find(out, "raw", "anomaly")["common"], 3)
        drop = find(out, "leave_one", omitted="a")
        self.assertEqual((drop["point"], drop["reversed"]), (-1., True))

    def test_paired_reference_and_weighted_raw(self):
        data = series("D", "a", 2)+series("D", "b", 0)+series("E", "c", 1)
        out = s.analyze(data[::-1])
        self.assertEqual((len(s.PAIRS), len(set(s.PAIRS))), (14, 14))
        design = dict(arms=s.ALL, pairs=[list(t) for t in s.PAIRS])
        pred = {a: {r["id"]: (r["scores"][a] if r["role"] == "calibration"
                              else (r["scores"][a], "single", None, None, None)) for r in data}
                for a in s.ALL}
        official, details = paired.quality({r["id"]: r for r in data}, pred, design, StringIO())
        pairs = {(q["dataset"], q["candidate"], q["reference"]): q for q in official["pairs"]}
        quality = {(q["dataset"], q["arm"]): q for q in official["quality"]}
        cuts = {(q["dataset"], q["product"], a): v["point"] for q in details["products"]
                for a, v in q["thresholds"].items()}
        for r in out["cuts"]:
            self.assertEqual(r["cut"], cuts[r["dataset"], r["product"], r["arm"]])
        for r in out["alarms"]:
            if r["kind"] == "other":
                continue
            m = {"normal": "fpr", "anomaly": "recall", "tiny": "tiny_recall"}[r["kind"]]
            d, a, b = r["dataset"], r["candidate"], r["reference"]
            q = pairs[d, a, b]
            for k in ("n", "rescued", "lost"):
                self.assertEqual(r[k], q["transitions"][m][k])
            for k in ("point", "lo", "hi", "valid"):
                self.assertEqual(r[k], q[m][k])
                fixed = {"point": "fixed", "lo": "fixed_lo", "hi": "fixed_hi", "valid": "valid"}[k]
                self.assertEqual(r[fixed], q["fixed_threshold"][m][k])
            for prefix, arm in (("ref", b), ("own", a)):
                v = quality[d, arm]
                self.assertEqual(r[prefix+"_hits"], v["numerator"][m])
                for k, key in (("pp", "point"), ("lo", "lo"), ("hi", "hi")):
                    self.assertEqual(r[prefix+"_"+k], v[m][key])

        rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
        for ds in ("D", "E"):
            effects = []
            for name in sorted({r["product"] for r in data if r["dataset"] == ds}):
                rows = [r for r in data if r["dataset"] == ds and r["product"] == name and r["role"] == "A"]
                w = paired.weights(rows, rng)[0][:paired.BASE]
                delta = np.array([r["scores"][OUT]-r["scores"][BASE] for r in rows])
                def mean(kind):
                    mask = np.array([paired.label(r) == kind for r in rows])
                    return (w[:, mask]*delta[mask]).sum(1)/w[:, mask].sum(1)
                effects.append(mean("tiny")-mean("normal"))
            v = np.mean(effects, axis=0)
            r = find(out, "raw", dataset=ds)
            self.assertEqual(r["valid"], 2000)
            np.testing.assert_allclose([r["point"], r["lo"], r["hi"]],
                                       [v[0], *np.percentile(v[1:], [2.5, 97.5])], atol=1e-12, rtol=0)

    def test_invalid(self):
        rows = [item("p", 0, "cal"), item("p", 0, "tiny")]
        for change in (dict(id=rows[0]["id"]), dict(group_id=rows[0]["group_id"]),
                       dict(role="other"), dict(role="calibration"), dict(product="bad"),
                       dict(scores={}), dict(scores=dict(rows[1]["scores"], uniform=np.inf))):
            with self.assertRaises(ValueError):
                s.analyze([rows[0], dict(rows[1], **change)], reps=3)


if __name__ == "__main__":
    unittest.main()
