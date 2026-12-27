"""Synthetic R126 timing only, no device or study inputs."""
from copy import deepcopy
import unittest

import numpy as np

import mask_effects as m
import mask_plan as plan
import paired
from test_timing_sensitivity import fixture
import timing_sensitivity as events


class MaskEffects(unittest.TestCase):
    def test_config(self):
        cfg = m.config()
        self.assertEqual(cfg["parents"], ["TA10", "DTA10e"])
        self.assertEqual((len(cfg["arms"]), len(cfg["pairs"])), (18, 34))
        self.assertEqual(cfg["samples"], ["latency_A"])
        self.assertEqual(cfg["pairs"], plan.PAIRS)
        self.assertEqual(m.config("Dx", "Tx", "DTxe")["timing"], ["Tx"])

    def test_precommit_includes_scoring(self):
        cfg=m.config()
        codes=set(cfg["code"])|{cfg["program"],cfg["decision"]}
        self.assertLessEqual(set(m.CLOCK_FILES),codes)
        state={"code":{name:str(j) for j,name in enumerate(sorted(codes))}}
        frozen=dict(deepcopy(state),decision_hash=state["code"][plan.CLOCK])
        meta=deepcopy(state)
        m.check_versions(state,frozen,meta)
        for target,names in ((frozen,m.CLOCK_FILES),(meta,["paired.py","timing_sensitivity.py","clock_effects.py"])):
            for name in names:
                with self.subTest(source=name):
                    saved=target["code"][name]
                    target["code"][name]="changed"
                    with self.assertRaises(ValueError):
                        m.check_versions(state,frozen,meta)
                    target["code"][name]=saved
        with self.assertRaises(ValueError):
            m.check_versions(state,dict(frozen,decision_hash="modified"),meta)

    def test_reconcile_and_event_filter(self):
        args, rows, data, baseline = fixture()
        annotation, source = events.flags(*args)
        truth = events.analyze(rows, data, annotation, baseline)[0]
        warnings = m.flags(source, data)
        self.assertEqual(warnings, {k for k, v in annotation.items() if k[1] >= 0 and v["flag"]})
        out = m.analyze(rows, data, warnings, baseline, truth)
        self.assertEqual((len(out["pairs"]), len(out["sensitivity"])), (27, 18))
        for row in out["pairs"]:
            self.assertEqual(row["observations"], (8 if row["dataset"] == "mixed" else 4) *
                             (2 if row["direction"] == "both" else 1))
            if row["reference"] == "b":
                self.assertAlmostEqual(row["matched_p50_point"], -10)
        blank, = (r for r in out["sensitivity"] if r["filter"] == "image_clean" and
                  r["dataset"] == "MVTec" and r["candidate"] == "a" and r["reference"] == "b")
        self.assertEqual(blank["matched_p50_valid"], 0)
        self.assertIsNone(blank["delta_p50_point"])
        drift = deepcopy(source)
        next(x for x in drift if x["pass_id"] == 0)["seq"] += 1
        with self.assertRaises(ValueError):
            m.flags(drift, data)
        truth[0]["ratio_p50_point"] += .001
        with self.assertRaises(ValueError):
            m.analyze(rows, data, warnings, baseline, truth)

    def test_difference_of_medians_and_group_draws(self):
        ms = dict(x=np.array([1., 1., 3., 3., 9., 9.]), y=np.array([2., 2., 8., 8., 1., 1.]))
        rows = [dict(group_id=g) for g in "aab"]
        w = np.array([[1, 1, 1], [0, 0, 2], [2, 2, 0], [1, 1, 1]])
        keep = np.ones(6, bool)
        x, y = [events.quantiles(v, w, keep) for v in ms.values()]
        result = m._comparison("toy", "x", "y", "both", "all", rows, w, ms, keep, x, y)
        self.assertEqual((result["groups"], result["images"], result["observations"]), (2, 3, 6))
        self.assertEqual(result["delta_p50_point"], 1)
        self.assertEqual(result["matched_p50_point"], -1)
        expanded = [[np.repeat(v, np.repeat(draw, 2)) for v in ms.values()] for draw in w[1:]]
        for key, values in (("matched_p50", [np.median(a-b) for a, b in expanded]),
                            ("delta_p95", [np.percentile(a, 95)-np.percentile(b, 95) for a, b in expanded])):
            np.testing.assert_allclose([result[key+"_lo"], result[key+"_hi"]], np.percentile(values, [2.5, 97.5]))

    def test_same_backend_changes_gap(self):
        times = {plan.OVERLAP: 380., plan.FULL: 420., plan.opt(plan.OVERLAP): 350., plan.opt(plan.FULL): 370.}
        q = {a: {key: np.full(4, ms) for key in m.Q} for a, ms in times.items()}
        row, = m._relative("mixed", "both", q)
        self.assertEqual(row["gap_change_p50_point"], 20)
        self.assertAlmostEqual(row["ratio_change_p95_point"], 350/370-380/420)

    def test_boundary_and_identity(self):
        rows = [dict(id="toy", sha256="key")]
        variants = [plan.opt(a) for a in plan.PROBES] + plan.PROBES
        data = {"toy": {}}
        for arm in variants:
            for j in (0, 1):
                elapsed = 400_000_001+j + (0 if plan.mode(arm) == "native" else -20_000_000)
                data["toy"][j, arm] = dict(id="toy", arm=arm, pass_id=j, role="A", sha256="key",
                    grid=[24, 24], text_rows=37, n=576, start_ns=10, end_ns=10+elapsed, ms=elapsed/1e6,
                    score=1., yes=-1., no=-2., bank_bytes=1, all_products_bytes=1, branch="same")
        def match(a, b):
            self.assertEqual(a["branch"], b["branch"])
        self.assertEqual(m.verify_outputs(rows, data, variants, match), 4)
        vals = [dict(dataset="mixed", filter="all", direction="both", observations=2,
                     candidate=plan.opt(a), reference=a, ratio_p50_point=.95, ratio_p50_valid=paired.REPS,
                     delta_p50_point=-20., ratio_p50_hi=1. if a == plan.FULL else .99) for a in plan.PROBES]
        # A direction-only estimate cannot substitute for the all-request comparison.
        vals.append(dict(vals[0], direction="reverse", delta_p50_point=-80.))
        good, flat = m.decisions(rows, data, vals)
        self.assertTrue(good["supported"])
        self.assertTrue(flat["at_least_20"])
        self.assertFalse(flat["supported"])
        rec = data["toy"][1, plan.opt(plan.OVERLAP)]
        rec["end_ns"] += 1
        vals[0]["delta_p50_point"] += .5e-6
        self.assertFalse(next(m.decisions(rows, data, vals))["at_least_20"])
        rec["ms"] = (rec["end_ns"]-rec["start_ns"])/1e6
        rec["branch"] = "different"
        with self.assertRaises(AssertionError):
            m.verify_outputs(rows, data, variants, match)
        rec.update(branch="same", score=.999)
        with self.assertRaises(ValueError):
            m.verify_outputs(rows, data, variants, match)


if __name__ == "__main__":
    unittest.main()
