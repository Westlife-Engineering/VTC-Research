"""Synthetic paired panels with unequal group sizes and opposite pass effects."""
import json
import statistics
import unittest
from unittest.mock import patch

import numpy as np

import overlap_effects as oe
import paired


def panel():
    arms = ["Full", oe.PARENT, *reversed(oe.CELLS)]
    design = dict(arms=arms, timed_arms=arms, pairs=[*oe.PAIRS, [oe.PARENT, "Full"]])
    items = []
    for ds in ("VisA", "MVTec"):
        for i, g in enumerate("aabcde"):
            sid = ds+str(i)
            items.append(dict(id=sid, image=sid, role="A", product="widget", dataset=ds,
                              group_id=ds+g, label=int(i >= 4), tiny=i == 5, sha256=sid))
    records = []
    for j in (0, 1):
        offsets = dict(zip(oe.CELLS, (0, 6 if j else -10, -5, -11), strict=True))
        for i in (reversed(range(len(items))) if j else range(len(items))):
            sid = items[i]["id"]
            for a in (reversed(arms) if j else arms):
                ms = 100 + i*i + 18*j + offsets.get(a, 20 if a == "Full" else 0)
                r = dict.fromkeys(oe.ov.COMMON, 0)
                r.update(id=sid, role="A", sha256=sid, pass_id=j, arm=a, pid=42, uuid="fake",
                         ms=float(ms), start_ns=1, end_ns=ms*1_000_000+1, warned=i == 0,
                         bank_bytes=i, all_products_bytes=100, peak_bytes=1000+i)
                records.append(r)
    ids = {r["id"]: r for r in items}
    with patch("paired.records", side_effect=lambda p: iter(items if p == ["m"] else records)):
        timing, ratios = paired.latency(ids, design, "m", ["log"])
        rows, _, data = paired.timing_data(ids, design, "m", ["log"])
    score = dict(timing=timing, ratios=ratios, design=design, seed=42, resamples=2000, split="A")
    run = dict(quality_matches=len(ids)*len(arms), paired=len(ids)*len(arms), timings={},
               peak=dict.fromkeys(arms, 1011), resident=dict.fromkeys(arms, 100))
    for a in arms:
        v = [r["ms"] for r in records if r["arm"] == a]
        run["timings"][a] = dict(p50=statistics.median(v), observed=len(v), ms_min=min(v),
                                 ms_max=max(v), transfer_min=0, transfer_max=11, transfer_mean=5.5)
    return rows, data, score, run


class OverlapEffects(unittest.TestCase):
    def test_config_and_signs(self):
        cfg = oe.config()
        self.assertEqual(cfg["name"], "DTA05f")
        self.assertEqual(cfg["parents"], ["TA05", "STA05"])
        self.assertEqual(cfg["samples"], ["latency_A"])
        self.assertFalse(cfg["pred"])
        self.assertEqual(len({frozenset(x) for x in oe.PAIRS}), 10)
        self.assertEqual(oe.contrasts([100, 90, 95, 89]),
                         dict(upload=-8, search=-3, interaction=4))
        with self.assertRaises(AssertionError):
            oe.config("TA01")

    def test_exact_primary_boundary(self):
        base, _, _, joint = oe.CELLS
        q = {}
        for p, value in (("p50", 95.), ("p95", 105.)):
            for arm, ms in ((joint, value), (base, 100.), (oe.PARENT, 100.)):
                q[arm, p] = (np.full(paired.BASE+2, ms),)
        q[base, "p50"][0][-1] = 95.
        verdict = oe._primary(q)
        self.assertTrue(verdict["point_pass"])
        self.assertEqual(verdict["delete_flips"], 1)
        self.assertFalse(verdict["net_tail_saved"])
        q[joint, "p95"][0][0] = 105.01
        self.assertFalse(oe._primary(q)["point_pass"])
        q[joint, "p95"][0][0] = 105.
        q[base, "p50"][0][0] = 95.
        self.assertFalse(oe._primary(q)["point_pass"])

    def test_repeated_group_oracle(self):
        rows, data, score, run = panel()
        result = oe.analyze(rows, data, score, run)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["effects"]), 18)
        self.assertEqual(len(result["pairs"]), 60)
        self.assertEqual(len(result["arms"]), 36)
        ds, part, w = list(oe.pools(rows))[-1]
        self.assertEqual(ds, "mixed")
        self.assertGreater(len(set(w[1:paired.BASE].sum(1))), 1)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        raw = np.array([[data[r["id"]][j, a]["ms"] for r in part for j in (0, 1)]
                        for a in oe.CELLS])
        # Literal group expansion. Each multiplicity repeats BOTH requests of the image.
        draws = np.array([np.percentile(np.repeat(raw, np.repeat(weight, 2), axis=1),
                                        [50, 95], axis=1) for weight in w])
        for i, p in enumerate(oe.QUANTILES):
            a, b, c, d = draws[:, i].T
            for key, vector in (("interaction", d-b-c+a), ("search", (d+c-b-a)/2),
                                ("upload", (d+b-a-c)/2)):
                r, = [z for z in result["effects"] if z["dataset"] == ds and
                      z["quantile"] == p and z["effect"] == key]
                self.assertEqual((r["observations"], r["groups"], r["ms_valid"]), (24, 10, 2000))
                self.assertAlmostEqual(r["ms_point"], vector[0])
                self.assertAlmostEqual(r["ms_delete_min"], min(vector[paired.BASE:]))
                np.testing.assert_allclose([r["ms_lo"], r["ms_hi"]],
                                           np.percentile(vector[1:paired.BASE], [2.5, 97.5]), atol=1e-10)
                if key == "interaction":
                    self.assertAlmostEqual(r["ms_forward"], 4.)
                    self.assertAlmostEqual(r["ms_reverse"], -12.)
            check, = [r for r in result["pairs"] if r["dataset"] == ds and r["quantile"] == p
                      and [r["candidate"], r["reference"]] == [oe.CELLS[3], oe.CELLS[0]]]
            self.assertAlmostEqual(check["ratio_point"], d[0]/a[0])
            self.assertAlmostEqual(check["ms_point"], d[0]-a[0])

    def test_reject_denominator_interval_and_identity_drift(self):
        rows, data, score, run = panel()
        arms = score["design"]["arms"]
        setup = dict(pid=42, uuid="fake")
        oe.check_requests(rows, data, arms, setup)
        data[rows[0]["id"]][1, oe.CELLS[2]]["score"] += 1
        with self.assertRaises(AssertionError):
            oe.check_requests(rows, data, arms, setup)
        for obj, key in ((run, "paired"), (score["timing"][0], "observations"),
                         (score["ratios"][-1]["p95"], "hi"), (run["timings"]["Full"], "observed")):
            old = obj[key]
            obj[key] += 1
            with self.assertRaises(AssertionError):
                oe.analyze(rows, data, score, run)
            obj[key] = old
        data[rows[-1]["id"]].pop((1, oe.PARENT))
        with self.assertRaises(AssertionError):
            oe.analyze(rows, data, score, run)


if __name__ == "__main__":
    unittest.main()
