"""In-memory fixtures only. No manifests, jobs, model imports or bootstrap."""
from copy import deepcopy
import unittest

import depth_effects as e
import depth_plan as d


def obs(prod, size, old, new, branch="L", cut=0, new_cut=0):
    return e.Obs(prod, size, branch, old, new,
                 (old > cut, new > cut, old > new_cut, new > new_cut))


def fixture():
    # Every arm is an increasing translation of the same scores. Calibration is
    # exactly on its own cut, A has a tied miss and a true positive per product.
    values = {a: {} for a in d.NAMES}
    ids, products, leave = {}, [], []
    design = dict(arms=d.NAMES, pairs=list(map(list, d.PAIRS)), factorials=d.FACTORS)
    count = dict(tiny_recall=0, recall=2, fpr=0)
    den = dict(tiny_recall=2, recall=4, fpr=2, macro_auroc=2)
    level = dict(tiny_recall=0., recall=50., fpr=0., macro_auroc=75.)
    ci = lambda v: dict(point=v, lo=v, hi=v, valid=2000)
    zero = {k: ci(0.) for k in level}
    quality, pairs, effects = [], [], []
    shifts = {a: 2*i for i, a in enumerate(d.NAMES)}
    for prod, offset in (("blue", -200), ("red", 200)):
        for name in ("cal", "normal", "tiny", "other"):
            i = prod+name
            ids[i] = dict(id=i, dataset="toy", product=prod, role="calibration" if name=="cal" else "A",
                          tiny=name=="tiny", label=int(name in ("tiny", "other")))
            for a in d.NAMES:
                values[a][i] = e.Value(offset+shifts[a]+int(name=="other"),
                                       "H" if name=="tiny" else "L")
        products.append(dict(dataset="toy", product=prod, calibration=1,
                             thresholds={a: ci(offset+shifts[a]) for a in d.NAMES}))
        for a, b in d.PAIRS:
            leave.append(dict(dataset="toy", candidate=a, reference=b, removed=prod,
                              **{k: 0. for k in level}))
    for a in d.NAMES:
        quality.append(dict(dataset="toy", arm=a, numerator=count, denominator=den,
                            **{k: ci(v) for k,v in level.items()}))
    for a,b in d.PAIRS:
        f = {k: ci((100. if shifts[a]>shifts[b] else 0.)-level[k]) for k in e.METRICS.values()}
        pairs.append(dict(dataset="toy", candidate=a, reference=b, fixed_threshold=f,
                          transitions={k:dict(n=den[k], rescued=0, lost=0) for k in f},
                          guard={k:dict(flags=[]) for k in f}, **zero))
    for factor in d.FACTORS:
        for what in ("first", "second", "interaction"):
            effects.append(dict(dataset="toy", factorial=factor, effect=what, **zero))
    summary = dict(design=design, split="A", seed=42, resamples=2000,
                   quality=quality, pairs=pairs, effects=effects)
    return ids, values, summary, dict(products=products, leave_product=leave)


class TestDepth(unittest.TestCase):
    def test_metadata(self):
        cfg = e.config(job="job", score="score")
        self.assertEqual(cfg["parents"], d.PARENTS+["R105","job","score"])
        self.assertEqual(cfg["pred"], cfg["parents"][:-1])
        self.assertEqual(len(e.FOCUS), 21)
        for a,b in e.MATCH.items():
            self.assertEqual(e.PLANS[a]["visual_layer_rows"], e.PLANS[b]["visual_layer_rows"])
            self.assertGreater(e.PLANS[a]["lm_dense_pairs"], e.PLANS[b]["lm_dense_pairs"])
        self.assertFalse(e._rule("tiny_recall", False, 0))
        self.assertTrue(e._rule("tiny_recall", True, -2))
        self.assertTrue(e._rule("fpr", False, 1))

    def test_collector(self):
        ids = {"i":dict(role="A", sha256="a"*64)}
        streams = {tag: [] for tag in e.config()["pred"]}
        src = {d.LAYOUTS[l]: d.SOURCE[l] for l in d.LAYOUTS}
        src.update({"P61-160510":"R01", d.REPLAY:"R105"})
        for a in d.NAMES:
            b = e.PARENT.get(a, a)
            r = dict(id="i", arm=a, **ids["i"], score=1., yes=-1., no=-2.,
                     branch={e.ROUTE:"L", d.REPLAY:"none"}.get(b, "single"))
            if a in e.PLANS:
                r.update(selected=[], hit=None, defect=None, coverage=None, schedule=e.PLANS[a],
                         initial_cells=list(range(e.PLANS[a]["visual"])))
            streams[src.get(a, "R139")].append(r)
        streams["R01"].append(dict(id="i",arm="unused"))
        self.assertEqual(e.collect(ids, streams)[1], {"unused":1})
        for k, bad in (("role","calibration"), ("sha256","wrong"), ("score",2), ("branch","H"),
                       ("selected",[0]), ("coverage",0), ("schedule",{}), ("initial_cells",[])):
            copy = deepcopy(streams)
            copy["R139"][0][k] = bad
            with self.assertRaises(ValueError):
                e.collect(ids, copy)
        streams["R105"].clear()
        with self.assertRaises(ValueError):
            e.collect(ids, streams)

    def test_rank_and_spread(self):
        rows = [obs("x", "tiny", i, j) for i,j in [(0,1),(1,1),(1,2)]]
        self.assertAlmostEqual(e._rho(rows), .5)
        self.assertIsNone(e._rho(rows[1:]))
        self.assertIsNone(e.retention(rows,"other")["rho"])
        # Product x gains half a win twice, y loses a full win once.
        rows = [obs("x","normal",0,0), obs("x","tiny",-1,0,"H"), obs("x","tiny",0,1,"H"),
                obs("y","normal",100,100), obs("y","tiny",101,99)]
        v = e.ordering(rows,"tiny")
        self.assertEqual((v["pairs"], v["gain"], v["loss"]), (3,1,1))
        self.assertEqual((v["ref_ties"], v["ties"]), (1,1))
        self.assertEqual((v["macro_pp"],v["pair_pp"]), (-25,0))
        self.assertEqual(e.ordering(rows,"tiny","H","L")["macro_pp"], 50.)
        self.assertIsNone(e.ordering(rows,"tiny","L","H")["auc"])

    def test_calls(self):
        v = e.retention([obs("x","normal",1,0), obs("x","normal",0,1),
                         obs("x","normal",1,-1,new_cut=-2)], "normal")
        self.assertEqual((v["own_rescued"], v["own_lost"]), (1,1))
        self.assertEqual((v["fixed_rescued"], v["fixed_lost"], v["fixed_canceled"]), (2,1,1))
        self.assertIsNone(v["ref_mean"])

    def test_factor_orientation(self):
        _, _, summary, _ = fixture()
        for arm, v in zip(d.FACTORS["timing_14"], (10, 20, 30, 50)):
            q = next(r for r in summary["quality"] if r["arm"] == arm)
            q["recall"]["point"] = v
        wanted = dict(first=15, second=25, interaction=10)
        for row in summary["effects"]:
            if row["factorial"] == "timing_14":
                v = wanted[row["effect"]]
                row["recall"] = dict(point=v, lo=v, hi=v, valid=2000)
        self.assertEqual({v["effect"]:v["point"] for v in e._effects("toy", summary)
                          if v["factorial"]=="timing_14" and v["metric"]=="recall"}, wanted)

    def test_whole_design_and_rejection(self):
        ids, values, summary, details = fixture()
        out = e.analyze(ids, values, summary, details)
        self.assertEqual(set(out), set(e.TABLES))
        self.assertEqual(len(out["pairs"]), 21*3)
        self.assertTrue(all(v["point"] == 0. and v["own_lost"] == v["own_rescued"] == 0
                            for v in out["pairs"]))
        self.assertTrue(all(v["fixed_lost"] == 2 for v in out["pairs"] if v["metric"]=="recall"))
        self.assertTrue(all(v["macro_pp"] in (0.,None) for v in out["ordering"]))
        summary["pairs"][0]["transitions"]["fpr"]["lost"] = 1
        with self.assertRaises(ValueError):
            e.analyze(ids, values, summary, details)
        summary["pairs"][0]["transitions"]["fpr"]["lost"] = 0
        details["leave_product"][0]["tiny_recall"] = -1
        with self.assertRaises(ValueError):
            e.analyze(ids, values, summary, details)
        details["leave_product"][0]["tiny_recall"] = 0
        details["products"][0]["thresholds"][e.ROUTE]["point"] += .25
        with self.assertRaises(ValueError):
            e.analyze(ids, values, summary, details)


if __name__ == "__main__":
    unittest.main()
