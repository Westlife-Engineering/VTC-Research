"""Synthetic checks for equal-phase inference. No files or devices required."""
from copy import deepcopy
from io import StringIO
import unittest

import numpy as np

import paired as p
import phase_effects as e
import phase_plan as plan


def fixture():
    """One high cal image per product, with 3 vs 1 tiny queries in opposite directions."""
    ids = {}
    sources = {k: [] for k in e.config()["pred"]}
    origin = {plan.NATIVE:"R01", "Full":"R01", "P61-160510":"R01",
              plan.PARENT:"R69", plan.SIMPLE:"R03"}
    for prod in ("A1", "A2"):
        def add(tag, size, group):
            sid = prod + tag
            role = "calibration" if tag.startswith("c") else "A"
            positive = size != "normal"
            ids[sid] = dict(id=sid, product=prod, dataset="toy", role=role, sha256="f"*64,
                group_id=prod + group, tiny=size=="tiny", label=int(positive),
                target=([0,1],[1,3]) if positive else None)
            for a in plan.NAMES:
                selected = plan.POSITIONS.get(a, [] if a=="Full" else list(range(192)))
                h = t = z = None
                if positive:
                    mask = set(selected) if selected else set(range(576))
                    t = 2
                    h = int(0 in mask)+int(1 in mask)
                    z = (int(0 in mask)+3*int(1 in mask))/4
                high = (a in e.SETS["DM"]) == (prod=="A1")
                x = float(tag=="c19" or (size=="tiny" and high))
                r = dict(id=sid, arm=a, role=role, sha256="f"*64, score=x, yes=x-2, no=-2.,
                         branch="single", selected=selected, hit=h, defect=t, coverage=z)
                sources[origin.get(a,"R140")].append(r)

        for j in range(20):
            add(f"c{j:02d}", "normal", f"c{j:02d}")
        add("n", "normal", "n")
        add("t", "tiny", "t")
        add("o", "other", "o")
        if prod == "A1":
            add("u", "tiny", "u")
            add("v", "tiny", "u")
    sources["R01"].append(dict(id="A1t", arm="unused"))
    return ids, sources


def oracle(ids):
    # A draw alarms on the high-scoring side iff c19 has multiplicity < 2.
    r1,r2 = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
    n = np.zeros(p.BASE)
    den = np.zeros(p.BASE)
    for prod, sign in (("A1",1),("A2",-1)):
        rows = sorted((v for v in ids.values() if v["product"]==prod), key=lambda v:v["id"])
        test = [v for v in rows if v["role"]=="A"]
        cal = [v for v in rows if v["role"]=="calibration"]
        w,_,_ = p.weights(test,r1)
        wc,_,_ = p.weights(cal,r2)
        count = w[:p.BASE,[v["tiny"] for v in test]].sum(axis=1)
        n += sign*count*(wc[:p.BASE,-1]<2)
        den += count
    return p.interval(100*n/den)


class PhaseTest(unittest.TestCase):
    def test_layout(self):
        patterns = e.layouts()
        self.assertEqual(patterns[plan.NATIVE], {i for i in range(576) if (i//24)%3==1})
        for f in ("DM","HV"):
            self.assertTrue(all(sum(j in patterns[a] for a in e.SETS[f])==2 for j in range(576)))
        cfg = e.config(job="run", score="results")
        self.assertEqual(cfg["parents"], ["R01","R03","R69","run","results"])
        self.assertEqual(cfg["pred"], cfg["parents"][:-1])

    def test_reject(self):
        ids, src = fixture()
        for k,v in (("hit",7), ("defect",1), ("coverage",-.1), ("selected",[]),
                    ("role","calibration"), ("score",20.), ("branch","L")):
            s = deepcopy(src)
            row = next(q for q in s["R01"] if q["id"]=="A1t" and q["arm"]==plan.NATIVE)
            row[k] = v
            with self.assertRaises(ValueError):
                e.collect(ids,s)
        src["R140"].append(src["R140"][0])
        with self.assertRaises(ValueError):
            e.collect(ids,src)

    def test_equal_averages(self):
        n = np.zeros((len(plan.NAMES),3))
        den = np.ones_like(n)
        n[e.IX["D"][0]] = 1.
        _, rates, diffs = e._pair_averages(n,den)
        self.assertAlmostEqual(rates["D"][0], 100/3)
        self.assertAlmostEqual(diffs["DM","HV"][0], 100/6)
        den[0,0] = 2
        with self.assertRaises(ValueError):
            e._pair_averages(n,den)

    def test_joint_draws_and_coverage(self):
        ids, sources = fixture()
        pred, ignored = e.collect(ids, sources)
        self.assertEqual(ignored, {"unused":1})
        design = dict(arms=plan.NAMES,pairs=list(map(list,plan.PAIRS)))
        summary, details = p.quality(ids,pred,design,StringIO())
        summary.update(design=design, split="A", resamples=2000, seed=42)
        out = e.analyze(ids,pred,summary,details)
        self.assertEqual(set(out),set(e.TABLES))
        row, = [r for r in out["contrasts"] if r["candidate"]=="DM" and r["metric"]=="tiny_recall"]
        self.assertEqual((row["point"],row["omit_min"],row["omit_max"],row["omit_opposite"]),
                         (50.,-100.,100.,1))
        for k,v in oracle(ids).items():
            self.assertAlmostEqual(row[k],v)
        self.assertLess(row["lo"], row["hi"])
        # Cells 0 and 1 share a row, but differ in column and both diagonals.
        self.assertAlmostEqual(row["hit_pp"],100/6)
        cells = [r for r in out["contact"] if r["family"]=="H" and r["size"]=="tiny"]
        self.assertEqual(len(cells),16)
        self.assertEqual(sum(r["images"] for r in cells if r["contact"]==1),4)
        net = {v["contact_change"]:v for v in out["net"] if v["candidate"]=="DM" and v["size"]=="tiny"}
        self.assertEqual((net["more"]["up"],net["more"]["down"],net["more"]["images"]), (3,1,4))
        self.assertIsNone(net["same"]["pp"])
        self.assertEqual(sum(net[k]["contribution_pp"] for k in ("more","same","fewer")),row["point"])
        summary["pairs"][0]["recall"]["lo"] += 1.
        with self.assertRaises(ValueError):
            e.analyze(ids,pred,summary,details)


if __name__ == "__main__":
    unittest.main()
