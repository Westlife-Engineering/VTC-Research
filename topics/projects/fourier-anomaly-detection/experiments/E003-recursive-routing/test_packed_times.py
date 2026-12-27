"""TA11 CPU fixtures. No imports of study, model or device entry points."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import packed_plan as plan
import packed_times as pt
import paired
import timing_sensitivity as events


def fixture():
    items = {}
    for ds in ("MVTec", "VisA"):
        for i, g in enumerate("aabc"):
            sid = ds+str(i)
            items[sid] = dict(id=sid, group_id=ds+g, product="item", dataset=ds, label=0,
                              tiny=False, role="A", image=sid, sha256=sid)
    arms = plan.ARMS
    order = [(j, i, a) for j in (0, 1) for i in (list(items) if not j else list(items)[::-1])
             for a in (arms if not j else arms[::-1])]
    logs, health = [], []

    def edge(ns, mask=0):
        health.append(dict(uuid="GPU-x", pid=1, seq=len(health), utc=1+ns/1e9, mono_ns=ns, reasons=mask,
                           sm=1300, temperature=60, power_mw=130000))

    edge(0)
    for idx, (j, i, a) in enumerate(order):
        packed = a in plan.QUALITY
        ms = 240+int(i[-1])+2*j-20*packed
        start = health[-1]["mono_ns"]+100
        end = start+ms*10**6
        edge(start-1, 8 if not j and i.startswith("VisA") and a == plan.packed("Full") else 0)
        edge(end+1)
        score = -1. if packed else 1.
        logs.append(dict(request=idx, uuid="GPU-x", pid=1, arm=a, pass_id=j, id=i, ms=float(ms),
                         sha256=i, role="A", start_ns=start, end_ns=end, before=2*idx+1, after=2*idx+2,
                         peak_bytes=100, bank_bytes=0, all_products_bytes=0, n=576, text_rows=37, grid=[24,24],
                         mask_record={"pack": True} if packed else {"reuse": True}, visual_hash=str(packed),
                         branch="L" if packed else "H", yes=-2.+score, no=-2., score=score))
    edge(health[-1]["mono_ns"]+100)
    annotation, edges = events.flags(logs, health, order, items, "GPU-x", 1)
    design = dict(arms=arms, timed_arms=arms, pairs=plan.PAIRS)
    with patch("paired.records", side_effect=lambda paths: iter(items.values() if paths == ["lock"] else logs)):
        timing, ratios = paired.latency(items, design, "lock", ["logs"])
        rows, _, data = paired.timing_data(items, design, "lock", ["logs"])
    base = dict(design=design, timing=timing, ratios=ratios)
    comparisons = events.analyze(rows, data, annotation, base)[0]
    return rows, data, pt.old.flags(edges, data), base, comparisons


def csv_rows(rows):
    return [{k: "" if v is None else str(v) for k,v in r.items()} for r in rows]


class PackedTimes(unittest.TestCase):
    def test_config_and_code(self):
        cfg = pt.config()
        self.assertEqual(cfg["parents"], ["TA11", "DTA11e"])
        self.assertEqual(cfg["timing"], ["TA11"])
        self.assertEqual(cfg["samples"], ["latency_A"])
        self.assertEqual(cfg["outputs"], ["summary.json", "decision.csv", "pairs.csv", "sensitivity.csv", "arms.csv", "precedence.csv"])
        self.assertEqual((len(cfg["arms"]), len(cfg["pairs"])), (6, 9))
        sources = set(cfg["code"]) | {cfg["program"], cfg["decision"]}
        self.assertLessEqual(set(pt.CLOCK_FILES) | set(pt.SHARED), sources)
        study = dict(code={f: str(i) for i, f in enumerate(sorted(sources))})
        clock = dict(code=deepcopy(study["code"]), decision_hash=study["code"][plan.CLOCK])
        event = dict(code={k: study["code"][k] for k in pt.SHARED})
        pt.check_versions(study, clock, event)
        for obj, key in ((clock, "packed_plan.py"), (event, "paired.py")):
            old = obj["code"][key]
            obj["code"][key] = "wrong"
            with self.assertRaises(ValueError):
                pt.check_versions(study, clock, event)
            obj["code"][key] = old

    def test_repeats_and_filters(self):
        rows, data, flags, base, event = fixture()

        def match(a, b):
            for k in ("arm", "branch", "score", "visual_hash"):
                self.assertEqual(a[k], b[k])

        self.assertEqual(pt.verify_outputs(rows, data, match), 48)
        result = pt.analyze(rows, data, flags, base, csv_rows(event))
        self.assertEqual([len(result[k]) for k in pt.TABLES], [3, 81, 54, 18, 5])
        self.assertTrue(all(r["supported"] and r["saved_ms"] == 20. for r in result["decision"]))
        self.assertTrue(all(r["matched_p50_point"] == -20. for r in result["pairs"]
                            if r["candidate"] in plan.QUALITY and r["reference"] not in plan.QUALITY))
        blank, = [r for r in result["sensitivity"] if r["dataset"] == "VisA" and
                  r["candidate"] == plan.packed("Full") and r["reference"] == plan.reuse("Full")
                  and r["filter"] == "image_clean"]
        self.assertEqual((blank["images"], blank["ratio_p50_valid"], blank["matched_p50_point"]), (0, 0, None))
        contrasts = csv_rows(result["pairs"]+result["sensitivity"])
        raw = csv_rows(event)
        pt._compare_csv(contrasts, raw)
        raw[0]["ratio_p95_point"] = "2.1"
        with self.assertRaises(ValueError):
            pt._compare_csv(contrasts, raw)
        v = data[rows[0]["id"]][1, plan.ARMS[0]]
        v["branch"] = "changed"
        with self.assertRaises(AssertionError):
            pt.verify_outputs(rows, data, match)
        v["ms"] += 1.
        with self.assertRaises(ValueError):
            pt.verify_outputs(rows, data, match)

    def test_first_slot_and_predecessor(self):
        rows,data,*_ = fixture()
        parts = list(pt.by_position(rows,data))
        self.assertEqual(sum(r["observations"] for r in parts),48)
        self.assertEqual(sum(r["previous_unknown"] for r in parts),1)
        self.assertTrue(all(r["paired_saved_ms"]==20. and r["observations"]==r["packed_faster"] for r in parts))
        r, = [r for r in parts if r["stratum"]=="packed_first_slot"]
        self.assertEqual((r["observations"],r["packed_after_packed"],r["forward"]),(8,1,0))
        r, = [r for r in parts if r["stratum"]=="reuse_first_slot"]
        self.assertEqual((r["observations"],r["reuse_after_reuse"],r["forward"]),(8,0,8))
        data[rows[0]["id"]][0,plan.ARMS[1]]["start_ns"]=2
        with self.assertRaises(ValueError):
            list(pt.by_position(rows,data))

    def test_integer_median_and_strict_upper_bound(self):
        rows = [dict(id="x")]
        data = {"x": {}}
        pairs = []
        for i, name in enumerate(plan.BASE):
            a, b = plan.packed(name), plan.reuse(name)
            for j in (0, 1):
                data["x"][j, b] = dict(start_ns=0, end_ns=300_000_000)
                data["x"][j, a] = dict(start_ns=0, end_ns=280_000_000+j*(i == 1))
            median = 280.+(i == 1)*.5e-6
            pairs.append(dict(dataset="mixed", candidate=a, reference=b, direction="both", filter="all",
                observations=2, ratio_p50_valid=2000, ratio_p50_point=median/300., delta_p50_point=median-300.,
                ratio_p50_hi=1. if i == 2 else .99, ratio_p95_point=1.051 if i == 0 else 1.05))
        result = list(pt.decisions(rows, data, pairs))
        self.assertEqual([r["supported"] for r in result], [True, False, False])
        self.assertEqual([r["tail_cost"] for r in result], [True, False, False])
        self.assertEqual(result[1]["saved_ms"], 19.9999995)
        pairs[1]["ratio_p50_valid"] -= 1
        with self.assertRaises(ValueError):
            list(pt.decisions(rows, data, pairs))


if __name__ == "__main__":
    unittest.main()
