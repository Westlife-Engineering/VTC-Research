"""Synthetic events, paired observations and independent checks. CPU only."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import paired
import timing_sensitivity as ts


def fixture():
    arms = ["a", "b", "c"]
    items = {}
    for ds in ("VisA", "MVTec"):
        for i, g in enumerate("aabc"):
            key = ds + str(i)
            items[key] = dict(id=key, image=key, role="A", dataset=ds, product="item",
                              group_id=ds+g, sha256=key, label=0, tiny=False)
    ids = list(items)
    warm = dict(id="warm", role="latency_warm", dataset="VisA", sha256="w")
    schedule = [(-1, "warm", a) for a in arms]
    schedule += [(j, sid, a) for j in (0,1) for sid in (ids if not j else ids[::-1])
                 for a in (arms if not j else arms[::-1])]
    alarms = {("VisA0",0,"a"): (8,32), ("VisA0",0,"b"): (64,0),
              ("VisA1",1,"b"): (0,128), ("VisA2",0,"a"): (0,12),
              ("warm",-1,"c"): (232,0)}
    for sid in ids[4:]:
        alarms[sid,0,"a"] = (8,0)
    logs, samples = [], []
    def edge(t, mask):
        samples.append(dict(uuid="GPU-x", pid=5, seq=len(samples), utc=1+t/1e9, mono_ns=t, reasons=mask,
                            sm=1000 if mask&232 else 1700, temperature=60, power_mw=150000))
    edge(1,32)
    for i, (j,sid,a) in enumerate(schedule):
        item = warm if j < 0 else items[sid]
        pre, post = alarms.get((sid,j,a), (4,0))
        ms = 100 + 10*arms.index(a) + (0 if j<0 else ids.index(sid)) + (2 if j == 1 else 0)
        start = samples[-1]["mono_ns"]+10
        end = start+int(ms*1e6)
        edge(start-5,pre)
        edge(end+5,post)
        logs.append(dict(request=i, uuid="GPU-x", pid=5, arm=a, pass_id=j, id=sid, ms=float(ms),
                         role=item["role"], sha256=item["sha256"], before=2*i+1, after=2*i+2,
                         start_ns=start, end_ns=end, peak_bytes=100, bank_bytes=0, all_products_bytes=0))
    edge(samples[-1]["mono_ns"]+1,4)
    design = dict(arms=arms, timed_arms=arms, pairs=[["a","b"],["a","c"],["b","c"]])
    with patch("paired.records", side_effect=lambda paths: iter(items.values() if paths==["lock"] else logs[3:])):
        timed, ratios = paired.latency(items, design, "lock", ["logs"])
        rows, _, data = paired.timing_data(items, design, "lock", ["logs"])
    return ((logs, samples, schedule, dict(items,warm=warm), "GPU-x", 5), rows, data,
            dict(design=design, timing=timed, ratios=ratios))


class TimingSensitivity(unittest.TestCase):
    def test_join_and_boundaries(self):
        args, *_ = fixture()
        annotations, events = ts.flags(*args)
        self.assertEqual(len(events), 1+1+5+4)
        self.assertIsNone(events[0]["request"])
        self.assertEqual(events[1]["pass_id"], -1)
        self.assertTrue(annotations["VisA0",0,"a"]["pre"])
        self.assertTrue(annotations["VisA0",0,"a"]["post"])
        self.assertFalse(annotations["VisA0",0,"c"]["flag"])
        self.assertTrue(all(e["masked"] & 232 for e in events))
        for key, wrong in (("pass_id",1), ("pid",6), ("before",3), ("request",8),
                           ("end_ns",1), ("sha256","bad"), ("ms",0)):
            bad = deepcopy(args)
            bad[0][3][key] = wrong
            with self.subTest(key=key), self.assertRaises(AssertionError):
                ts.flags(*bad)
        with self.assertRaises(AssertionError):
            ts.flags(args[0], args[1][:-1], *args[2:])

    def test_ragged_weights_and_no_survivors(self):
        x = np.array([1.,30.,12.,8.,14.,20.])
        w = np.array([[1,1,1], [0,2,1], [0,0,0], [2,2,1]])
        for bits in ([1,1,1,1,1,1], [1,1,0,1,0,0], [0]*6):
            keep = np.array(bits, bool)
            result = ts.quantiles(x,w,keep)
            for i, row in enumerate(w):
                values = np.repeat(x, np.repeat(row,2)*keep)
                for p in (50,95):
                    if len(values):
                        self.assertAlmostEqual(result[f"p{p}"][i], np.percentile(values,p))
                    else:
                        self.assertTrue(np.isnan(result[f"p{p}"][i]))

    def test_filters_match_original_and_do_not_propagate(self):
        args, rows, data, base = fixture()
        annotation, _ = ts.flags(*args)
        pairs, warnings, arms = ts.analyze(rows, data, annotation, base)
        p = {(x["dataset"], x["candidate"]+x["reference"], x["filter"]): x for x in pairs}
        self.assertEqual(len(p), 3*3*3)
        self.assertEqual(p["VisA","ab","pass_clean"]["observations"], 5)
        self.assertEqual(p["VisA","ab","image_clean"]["observations"], 2)
        self.assertEqual(p["VisA","ac","pass_clean"]["observations"], 6)
        self.assertEqual(p["MVTec","bc","image_clean"]["observations"], 8)
        self.assertEqual(p["MVTec","ab","pass_clean"]["one_pass"], 4)
        empty = p["MVTec","ab","image_clean"]
        self.assertEqual(empty["ratio_p95_valid"], 0)
        self.assertIsNone(empty["candidate_p50_point"])
        self.assertIsNone(empty["ratio_minus_all_p95_hi"])
        self.assertEqual(p["mixed","ab","pass_clean"]["observations"], 9)
        self.assertEqual(p["mixed","ab","all"]["ratio_p50_valid"], 2000)
        self.assertEqual(p["mixed","ab","all"]["ratio_minus_all_p95_hi"], 0)
        for k in ("point","lo","hi","valid"):
            self.assertEqual(p["MVTec","bc","image_clean"]["ratio_p95_"+k],
                             p["MVTec","bc","all"]["ratio_p95_"+k])
        w = {x["side"]:x for x in warnings if x["direction"]=="both" and x["dataset"]=="VisA"
             and x["candidate"]=="a" and x["reference"]=="b"}
        self.assertEqual([w[s]["observations"] for s in ("neither","candidate_only","reference_only","both")],
                         [5,1,1,1])
        self.assertEqual(w["candidate_only"]["candidate_first"],1)
        self.assertEqual(w["reference_only"]["reference_first"],1)
        a = next(x for x in arms if x["dataset"]=="VisA" and x["arm"]=="a"
                 and x["condition"]=="flag" and x["direction"]=="both")
        self.assertEqual((a["matched"],a["matched_delta_p50_ms"],a["matched_faster"]), (2,-2.,2))
        self.assertEqual(a["pre_post"],1)
        base["ratios"][0]["p95"]["lo"] += .1
        with self.assertRaises(AssertionError):
            ts.analyze(rows, data, annotation, base)

    def test_config(self):
        cfg = ts.config("T","D",[("candidate","Full")],"records/t.md")
        self.assertEqual(cfg["parents"],["T"])
        self.assertEqual(cfg["pairs"],[["candidate","Full"]])
        self.assertEqual((cfg["seed"],cfg["resamples"],cfg["mask"]),(42,2000,232))
        for pairs in ([("a","a")], [("a","b"),("a","b")]):
            with self.assertRaises(ValueError):
                ts.config("T","D",pairs,"records/t.md")


if __name__ == "__main__":
    unittest.main()
