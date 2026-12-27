"""In-memory synthetic records only. No model or NVML access."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import clock_effects as ce
import paired


def fixture():
    arms = ["Full", *reversed(ce.CELLS)]
    manifest = []
    for ds in ("VisA", "MVTec"):
        for i, group in enumerate("aabcde"):
            sid = ds + str(i)
            manifest.append(dict(id=sid, image=sid, role="A", product="item", dataset=ds,
                                 group_id=ds+group, label=int(i >= 4), tiny=i == 5))
    design = dict(arms=arms, timed_arms=arms, pairs=[[ce.CELLS[1], ce.CELLS[0]]],
                  factorials={"mean_action": ce.CELLS})
    logs = []
    for j in (0, 1):
        for i in (range(len(manifest)) if not j else reversed(range(len(manifest)))):
            for arm in (arms if not j else reversed(arms)):
                delta = [0, 100, (106 if j else 90), 95, 89]
                ms = float(100 + i + delta[(["Full"] + ce.CELLS).index(arm)])
                logs.append(dict(id=manifest[i]["id"], arm=arm, pass_id=j, ms=ms,
                                 bank_bytes=0, peak_bytes=4, all_products_bytes=0))
    ids = {r["id"]: r for r in manifest}
    with patch("paired.records", side_effect=lambda paths: iter(manifest if paths == ["m"] else logs)):
        timed, ratios = paired.latency(ids, design, "m", ["log"])
        rows, _, data = paired.timing_data(ids, design, "m", ["log"])
    summary = dict(design=design, timing=timed, ratios=ratios, seed=42, resamples=2000)
    return rows, data, summary


def health_fixture():
    def sample(t, clock=1710):
        return dict(mono_ns=t, sm=clock, temperature=50, power_mw=150000)
    readings = [sample(1)]
    records = []
    seq = [(-1, f"warm-{i}") for i in range(10)] + [(0, "x"), (0, "y"), (1, "y"), (1, "x")]
    for j, sid in seq:
        for arm in (("a", "b") if j != 1 else ("b", "a")):
            i = len(records)
            t = readings[-1]["mono_ns"] + ce.cadence.IDLE_NS
            readings.extend([sample(t, 900), sample(t+1_000_100)])
            records.append(dict(request=i, id=sid, pass_id=j, arm=arm, ms=1.0, bank_bytes=33,
                                before=2*i+1, after=2*i+2, start_ns=t+50, end_ns=t+1_000_050))
    readings.append(sample(readings[-1]["mono_ns"]+1))
    return records, readings, {"x": "VisA", "y": "MVTec"}, ["a", "b"]


class ClockEffects(unittest.TestCase):
    def test_math(self):
        self.assertEqual(ce.contrasts([100, 90, 95, 89]), dict(
            remove_mean_UB=-10, remove_mean_J=-6, replace_UB_with_J_PKB=-5,
            replace_UB_with_J_no_mean=-1, joint=-11, mean_removal=-8,
            high_action=-3, interaction=4))
        ms = np.array([41., 10., 17., 22.])
        weights = np.array([[1, 1, 1, 1], [2, 1, 0, 2], [0, 0, 0, 0]])
        got = ce.single_pass(ms, weights)
        for p in (50, 95):
            for i in (0, 1):
                self.assertAlmostEqual(got[f"p{p}"][i], np.percentile(np.repeat(ms, weights[i]), p))
            self.assertTrue(np.isnan(got[f"p{p}"][2]))

    def test_score_identity_and_order(self):
        rows, data, score = fixture()
        effects, orders = ce.analyze(rows, data, score)
        json.dumps([effects, orders], allow_nan=False)
        self.assertEqual(len(effects), 3*2*8)
        self.assertEqual(len(orders), 3*2*6)
        for x in effects:
            if x["effect"] == "interaction":
                self.assertAlmostEqual(x["forward_point"], 4.)
                self.assertAlmostEqual(x["reverse_point"], -12.)
                self.assertAlmostEqual(x["reverse_minus_forward_lo"], -16.)
                self.assertEqual(x["both_valid"], 2000)
                self.assertTrue(x["opposite_sign"])
        for x in orders:
            if x["reference"]:
                self.assertAlmostEqual(x["forward_point"], -10)
                self.assertAlmostEqual(x["reverse_point"], 6)
                self.assertTrue(x["opposite_sign"])
        score["ratios"][0]["p50"]["hi"] += .1
        with self.assertRaises(AssertionError):
            ce.analyze(rows, data, score)

    def test_shared_draws(self):
        rows, _, _ = fixture()
        (d, first, w), (_, second, v), (_, mix, pooled) = list(ce.pools(rows))
        self.assertEqual(d, "MVTec")
        self.assertEqual(mix, first + second)
        np.testing.assert_array_equal(w[:paired.BASE, 0], w[:paired.BASE, 1])
        np.testing.assert_array_equal(pooled[:paired.BASE], np.hstack([w[:paired.BASE], v[:paired.BASE]]))
        self.assertGreater(len(set(w[1:paired.BASE].sum(1))), 1)

    def test_health(self):
        records, readings, ids, arms = health_fixture()
        table, span = ce.boundaries(records, readings, ids, arms)
        self.assertEqual(span["all_request_ms"], 28.)
        self.assertEqual(span["measured"]["request_ms"], 8.)
        self.assertEqual(span["prescribed_idle_ms"], 14000.)
        self.assertEqual(len(table), 20)
        for r in table:
            self.assertEqual(r["pre_sm_mhz_min"], 900)
            self.assertEqual(r["post_sm_mhz_max"], 1710)
            self.assertEqual(r["gap_ms_min"], 500.)
            self.assertAlmostEqual(r["between_requests_ms_max"], 500.0001)
            self.assertEqual(r["bank_h2d_bytes_sum"], r["requests"]*33)
        readings[1]["mono_ns"] -= 1
        with self.assertRaises(AssertionError):
            ce.boundaries(records, readings, ids, arms)

    def test_config(self):
        cfg = ce.config("TC03a", "STC03a")
        self.assertEqual(cfg["parents"], ["TC03a", "STC03a"])
        self.assertEqual(cfg["samples"], ["latency_A"])
        self.assertFalse(cfg["pred"])
        with self.assertRaises(AssertionError):
            ce.config("T03", "ST03")
