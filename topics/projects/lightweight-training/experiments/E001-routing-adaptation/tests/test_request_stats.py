"""Artificial CPU clocks and answers. No manifests, model, inference or GPU."""
import json
import unittest

import numpy as np

from lt.request_stats import summarize
from lt.timing_panel import arm_order, paired_latency


ARMS = ["full", "half", "same"]


def panel(n=4, repeats=3, names=ARMS):
    rows = []
    for r in range(repeats):
        for i in range(n):
            for rank, name in enumerate(arm_order(names, i, r)):
                j = i % 4
                candidate = name == "half"
                scale = 500_000 if candidate else 1_000_000
                ttft = (1 + i + r * (i % 3 + 1)) * scale
                generated = (1, 2, 3, 8)[j]
                last = ttft + (generated - 1) * (j + 2) * scale
                pred = ("AAB?" if candidate else "ABAB")[j]
                rows.append(dict(index=i, repeat=r, arm=name, order=rank, qid=f"q{i}", group_id=f"g{i}",
                                 field=("vis", "type", "loc", "binding")[j], answer="A", pred=pred,
                                 invalid=pred == "?", text_ok=pred == "A" and (not candidate or j != 0),
                                 ttft_ns=ttft, last_ns=last, elapsed_ns=last + scale, cpu_ns=2 * last,
                                 generated=generated, stop="limit" if generated == 8 else "eos",
                                 input_length=160 + j, kq=64, kr=16, baseline_bytes=100 + j,
                                 peak_bytes=158 + 2 * j, peak_reserved=200, transfer_bytes=64))
    return rows


class RequestStatsTest(unittest.TestCase):
    def test_all_pairs_and_quality(self):
        rows = panel()
        out = summarize(rows, ARMS, 4, 3, draws=45)
        self.assertEqual(out, summarize(rows[::-1], ARMS, 4, 3, draws=45))
        json.dumps(out, allow_nan=False)
        self.assertEqual(len(out["contrasts"]), 18)
        self.assertEqual(len(out["transitions"]), 6)
        first, text = out["transitions"][:2]
        self.assertEqual(first, dict(reference="full", arm="half", criterion="first", n=4,
                                     reference_correct=2, correct=2, rescued=1, lost=1,
                                     both_correct=1, both_wrong=1))
        self.assertEqual((text["criterion"], text["rescued"], text["lost"]), ("text", 1, 2))
        half = out["summary"][1]
        self.assertEqual((half["correct"], half["text_correct"], half["invalid"]), (2, 1, 1))
        self.assertEqual((half["vis_n"], half["vis_correct"], half["vis_text_correct"]), (1, 1, 0))
        for row in out["contrasts"]:
            ratio = {("full", "half"): 2, ("full", "same"): 1, ("half", "same"): .5}
            expected = ratio[row["reference"], row["arm"]]
            for suffix in ("", "_lo", "_hi"):
                self.assertEqual(row["speedup" + suffix], expected)
            self.assertAlmostEqual(row["delta_ms"], row["ms"] - row["reference_ms"])
            self.assertIn("repeat_2_delta_ms", row)

    def test_time_units_and_denominators(self):
        rows = panel()
        out = summarize(rows, ARMS, 4, 3, draws=4)
        x = out["summary"][0]
        self.assertEqual((x["n"], x["requests"], x["eos"], x["limit"], x["fixed"]), (4, 12, 9, 3, 0))
        self.assertEqual((x["input_length_mean"], x["generated_mean"], x["transfer_bytes_max"]),
                         (161.5, 3.5, 64))
        self.assertEqual((x["output_ids"], x["decode_ids"], x["decode_requests"]), (42, 30, 9))
        self.assertEqual(x["decode_ms"], 3 * (3 + 8 + 35))
        self.assertAlmostEqual(x["tpot_ms"], 4.6)
        self.assertAlmostEqual(x["decode_ids_per_s"], 1000 / 4.6)
        self.assertEqual((x["baseline_bytes"], x["incremental_peak"], x["peak_bytes"], x["peak_reserved"]),
                         (103, 61, 164, 200))
        full = [r for r in rows if r["arm"] == "full"]
        self.assertAlmostEqual(x["requests_per_s"], 12e9 / sum(r["elapsed_ns"] for r in full))
        self.assertAlmostEqual(x["cpu_mean_ms"], 2 * x["last_mean_ms"])
        for metric in ("ttft", "last", "e2e"):
            row = next(r for r in out["contrasts"] if r["arm"] == "same" and
                       r["metric"] == metric and r["percentile"] == "p95")
            self.assertEqual(row["ms"], x[metric + "_p95_ms"])

    def test_one_id_fixed_pilot(self):
        rows = panel(n=2, repeats=1)
        for x in rows:
            x.update(stop="fixed", generated=1, last_ns=x["ttft_ns"])
        out = summarize(rows, ARMS, 2, 1, draws=3)
        for x in out["summary"]:
            self.assertEqual((x["fixed"], x["decode_ids"], x["decode_requests"]), (2, 0, 0))
            self.assertIsNone(x["tpot_ms"])
            self.assertIsNone(x["decode_ids_per_s"])
        self.assertNotIn("repeat_1_delta_ms", out["contrasts"][0])

    def test_paired_bootstrap_matches_t1_and_per_repeat(self):
        # Three clocks, non-proportional times and a partial final resampling block.
        rows = panel(n=192)
        expected = [{"group_id": f"g{i}", "field": "vis", "questions": {"vis": {"question_id": f"q{i}"}}}
                    for i in range(192)]
        for x in rows:
            if x["arm"] == "half":
                for clock in ("ttft_ns", "last_ns", "elapsed_ns"):
                    x[clock] += (x["index"] % 5) * (x["repeat"] + 1) * 1_000_000
        out = summarize(rows, ARMS, 192, 3, draws=75)
        for metric, clock in (("ttft", "ttft_ns"), ("last", "last_ns"), ("e2e", "elapsed_ns")):
            timings = {(x["qid"], x["repeat"], x["arm"]): x[clock] / 1e6 for x in rows}
            prior = paired_latency(expected, ARMS, timings, draws=75)
            for item in out["contrasts"]:
                if item["reference"] != "full" or item["metric"] != metric:
                    continue
                target = next(v for v in prior["rows"] if v["arm"] == item["arm"]
                              and v["percentile"] == item["percentile"])
                for k in target:
                    self.assertEqual(item[k], target[k])
                p = int(item["percentile"][1:])
                for r in range(3):
                    def quantile(a):
                        return np.percentile([v for (_, rep, arm), v in timings.items() if rep == r and arm == a], p)
                    self.assertEqual(item[f"repeat_{r}_delta_ms"], quantile(item["arm"]) - quantile("full"))

    def test_malformed(self):
        rows = panel()
        for key, value in (("index", -1), ("repeat", 3), ("order", 1), ("arm", "unknown"),
                           ("ttft_ns", False), ("last_ns", float("inf")), ("elapsed_ns", 42),
                           ("cpu_ns", float("nan")), ("generated", 0), ("stop", "fixed"),
                           ("input_length", 80), ("transfer_bytes", -1), ("peak_reserved", 105),
                           ("group_id", "other"), ("qid", "other"), ("answer", "B"),
                           ("invalid", True), ("text_ok", 1), ("pred", "B")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([dict(rows[0], **{key: value})] + rows[1:], ARMS, 4, 3, draws=2)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], ARMS, 4, 3)
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            summarize(rows[:-1] + rows[:1], ARMS, 4, 3)
        with self.assertRaisesRegex(ValueError, "duplicate workpiece"):
            summarize([dict(x, group_id="same") for x in rows], ARMS, 4, 3)
        with self.assertRaisesRegex(ValueError, "duplicate qid"):
            summarize([dict(x, qid="same") for x in rows], ARMS, 4, 3)


if __name__ == "__main__":
    unittest.main()
