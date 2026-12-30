"""Synthetic M10 paired medians and quality. No GPU, assets or temporary files."""
import csv
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_offer_stats as st


def synthetic(n=12, flips=True):
    cases, times = [], []
    for i in range(n):
        j = i % 4
        for s in st.SUPPORTS:
            for arm in st.ARMS:
                common = dict(pair_id=str(i), support=s, arm=arm,
                              product=str(i//60 if n == 1080 else i//4), batch=str(i//10 % 6),
                              camera="C1", bin="tiny" if i < (624 if n == 1080 else 5) else "large",
                              code="QS" if i < (280 if n == 1080 else 3) else "other")
                case = dict(common, V_no_type=0)
                for role in st.ROLES:
                    early = int(j == 0)
                    changed = flips and arm == "c" and ((role == "V") == (s == "R1"))
                    alarm = int(j == 1 or j == (3 if changed ^ (role == "N" and s == "R2") else 2))
                    diag = int(role == "V" or j != 3)
                    binary = 1-early
                    calls = binary+alarm
                    for k,v in dict(binary=binary, type=alarm, visual=28*calls, blocks=16*(1+binary),
                                    yes=alarm if binary else "", diag=diag if binary else "").items():
                        case[role+"_"+k] = v
                    if role == "V":
                        loc = "" if (i < 86 if n == 1080 else j == 2) else alarm
                        case.update(hit=alarm, located=loc, type_correct=alarm*diag, joint=loc)
                    else:
                        case.update(fp=alarm, n_type_wrong=alarm*(1-diag))
                    short = int(arm == "c" and binary)
                    times.append(dict(common, role=role, view_id=role+str(i), gpu=str(i//4%2),
                        early=early, binary=binary, type=alarm, alarm=alarm, visual=28*calls,
                        tokens=calls*2, input=binary*84+alarm*133, ms=20+binary*80+alarm*30-short*6,
                        visual_ms=10+binary*30-short*4, tail_ms=12-short*4 if binary else ""))
                cases.append(case)
    return [[{k:str(v) for k,v in z.items()} for z in rows] for rows in (cases,times)]


def first(rows, **filters):
    row, = [z for z in rows if all(z[k] == v for k,v in filters.items())]
    return row


def encode(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


class OfferStats(unittest.TestCase):
    def test_whole_product_quantiles_are_not_percentiles_of_differences(self):
        x = np.array([41,18,40,30,32,70,12],float)
        g = np.array([2,0,1,0,1,0,2])
        w = st.bootstrap(3,300,42)
        raw = [np.repeat(x, weight[g]) for weight in w]
        np.testing.assert_allclose(st.means(x,g,w), [r.mean() for r in raw])
        np.testing.assert_allclose(st.p95(x,g,w), [np.quantile(r,.95) for r in raw])
        y = x[::-1]
        self.assertEqual(st.p95(x,g,w)[0]-st.p95(y,g,w)[0], 0)
        self.assertGreater(st.p95(x-y,g,w)[0], 0)
        self.assertTrue(np.isnan(st.p95(x,g,np.array([[1,1,1],[0,0,0]]))[1]))

    def test_dual_alarm_intersection_union_and_unavailable_location(self):
        cases, times = synthetic()
        data, samples = st.align(cases[::-1], times[::2]+times[1::2])
        tables, audit = st.analyze(data,samples,draws=80)
        a = first(tables["main"], support="both", arm="a")
        c = first(tables["main"], support="both", arm="c")
        self.assertEqual((a["hit"],c["hit"],a["fp"],c["fp"]), (6,3,9,6))
        self.assertEqual((a["both_fp"],c["both_fp"],a["any_hit"],c["any_hit"]),(3,6,6,9))
        self.assertEqual((a["joint_n"],c["located_n"],c["hit_n"],c["type_correct_n"]),(9,9,12,12))
        self.assertEqual((a["joint"],c["joint"]),(3,3))
        self.assertIn(["quality","both","hit"],audit["failed"])
        self.assertNotIn(["quality","both","joint"],audit["failed"])
        r = first(tables["ci"], support="R1", metric="hit")
        self.assertEqual((r["gained"],r["lost"],r["contrast"]),(3,3,0))
        qq = first(tables["ci"], support="R1", metric="hit_QS")
        self.assertEqual((qq["n"],qq["lost"],qq["gained"]),(3,1,0))
        self.assertLess(qq["draws"],80)
        qa = first(tables["conditional"], support="R1", group="a_only", metric="V_diag")
        self.assertEqual((qa["pool"],qa["eligible"],qa["n"],qa["value"]),(12,9,3,3))
        live = first(tables["conditional"], support="R1", group="a_only", metric="type_correct")
        self.assertEqual((live["value"],live["control"]),(0,3))

    def test_actual_cost_decomposition_and_drift(self):
        tables, audit = st.analyze(*st.align(*synthetic()), draws=32)
        self.assertEqual(len(tables["screen"]),26)
        per = {z["group"]:z for z in tables["cost"] if z["support"] == "R1" and z["role"] == "V"}
        self.assertEqual((per["early"]["n"],per["early"]["c_tokens"],per["early"]["a_calls"]),(3,0,0))
        self.assertEqual((per["a_only"]["a_type"],per["a_only"]["c_type"],per["a_only"]["a_tokens"],
                          per["a_only"]["c_tokens"]),(3,0,12,6))
        for field in ("n","a_input","c_visual","wall_delta_per_request"):
            self.assertAlmostEqual(sum(per[k][field] for k in ("both_alarm","neither","a_only","c_only")),
                                   per["all"][field])
        z = first(tables["drift"], support="R1", role="V", metric="ms", group="continued_same")
        self.assertEqual((z["contrast"],z["gpu_contrast"],z["early_delta"]),(-6,-6,0))
        z = first(tables["timing"], support="R2", role="all", metric="tail_ms", group="continued")
        self.assertEqual((z["n"],z["contrast"],z["hi"]),(18,-4,-4))
        self.assertNotIn(["timing","R2","tail_ms"],audit["failed"])

    def test_no_change_passes_quality_and_drift_can_veto_speed(self):
        cases, times = synthetic(flips=False)
        tables, audit = st.analyze(*st.align(cases,times), draws=32)
        self.assertTrue(audit["passed"])
        for r in times:
            if r["arm"] == "c" and r["early"] == "1" and r["support"] == "R2":
                r["ms"] = "14"
        tables, audit = st.analyze(*st.align(cases,times), draws=32)
        self.assertEqual(audit["failed"], [["drift","R2","ms"]])
        self.assertFalse(audit["passed"])

    def test_same_device_sensitivity_and_coverage(self):
        # Delta -4 vs -2 on GPU 0, -4 vs -7 on GPU 1, no early control on GPU 2.
        delta = np.array([-4,-4,-4,-4,-2,-7])
        gpu = np.array([0,0,1,2,0,1])
        active = np.arange(len(gpu)) < 4
        g = np.array([0,1,1,0,0,1])
        n, adj = st.drift_by_gpu(delta,gpu,active,~active,g,np.array([[1,1],[0,2],[2,0]]))
        self.assertEqual(n,3)
        np.testing.assert_allclose(adj,[-1/3,3,-2])

    def test_gate_equality_and_interval_warning(self):
        r = dict(contrast=-.02, lo=-.03, hi=.01)
        z = st.screen("quality","R1","hit",r,">=",-.02)
        self.assertEqual((z["passed"],z["interval"]),(1,"crosses"))
        z = st.screen("timing","R1","visual_ms",dict(r,hi=0),"<",0,negative_ms=0)
        self.assertEqual((z["passed"],z["point_meets"]),(0,1))
        z = st.screen("timing","R1","mean_ms_relative",dict(r,hi=-.01),"<=",-.02,negative_ms=-1.)
        self.assertEqual((z["passed"],z["interval"]),(1,"crosses"))
        z = st.screen("timing","R1","p95_ms",dict(r,contrast=0),"<=",0)
        self.assertEqual(z["passed"],1)

    def test_bad_joins_and_invalid_measurements_rejected(self):
        cases, times = synthetic()
        for bad in (cases[:-1],cases+[cases[0]]):
            with self.assertRaises(ValueError):
                st.align(bad,times)
        for i,bad in ((0,dict(tail_ms="0")), (0,dict(tokens="1")), (2,dict(gpu="other")),
                      (2,dict(view_id="other")), (8,dict(ms="nan")), (8,dict(visual_ms="")),
                      (8,dict(visual="28")), (8,dict(early="1")), (8,dict(tail_ms=""))):
            with self.subTest(i=i,bad=bad), self.assertRaises(ValueError):
                st.align(cases,times[:i]+[dict(times[i],**bad)]+times[i+1:])
        for i,bad in ((0,dict(V_diag="1")), (4,dict(joint="0")), (4,dict(V_yes="")),
                      (5,dict(located="0",joint="0")), (4,dict(n_type_wrong="1"))):
            with self.subTest(i=i,bad=bad), self.assertRaises(ValueError):
                st.align(cases[:i]+[dict(cases[i],**bad)]+cases[i+1:],times)

    def test_audited_input_and_output_on_synthetic_full_shape(self):
        cases, times = synthetic(1080)
        files = {"cases.csv":encode(cases), "times.csv":encode(times)}
        meta = dict(n=1080,manifest=st.MANIFEST,sha={k:st.sha(v) for k,v in files.items()})
        files["audit.json"] = json.dumps(meta).encode()
        with patch.object(st,"read",side_effect=lambda p,h:files[p.name]):
            data, samples = st.load(Path("synthetic"),{})
            tables, audit = st.analyze(data,samples)
            self.assertEqual(len(audit["products"]),18)
            self.assertEqual(len(tables["main"]),6)
            self.assertEqual(first(tables["main"],support="both",arm="a")["located_n"],994)
            weights = st.bootstrap(18,4000,42)[1:]
            for z in tables["screen"]:
                delta = z["value"]-z["control"]
                if z["section"] == "quality":
                    delta /= z["n"]
                elif z["metric"] == "mean_ms_relative":
                    delta /= z["control"]
                self.assertAlmostEqual(z["contrast"],delta)
                # This synthetic QS subset occupies just the first five products.
                threshold = {"hit_QS":5,"hit_tiny":11}.get(z["metric"],18)
                subset = [int(p) < threshold for p in audit["products"]]
                self.assertEqual(z["draws"],int((weights[:,subset].sum(1) > 0).sum()))
                self.assertEqual(bool(z["passed"]), bool(z["point_meets"]) and
                                 (not z["require_negative_ci"] or z["ms_hi"] < 0))
            json.dumps(audit,allow_nan=False)
            files["times.csv"] += b"\n"
            with self.assertRaisesRegex(ValueError,"changed times.csv"):
                st.load(Path("synthetic"),{})


if __name__ == "__main__":
    unittest.main()
