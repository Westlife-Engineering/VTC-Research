"""Synthetic D134 checks, including exhaustive thresholds on all A scores."""
import itertools
import json
import math
import random
import unittest

import tail_capacity as tc


def item(product, i, scores, label=0, tiny=False, role="A", ds="VisA"):
    sid = f"{ds}/{product}/{role}/{i}"
    return dict(id=sid, group_id=sid, product=product, dataset=ds, role=role,
                label=label, tiny=tiny, **dict(zip(tc.ARMS, scores, strict=True)))


def one(rows, **where):
    row, = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return row


def counts(a, arm, cut):
    hits = [r for r in a if r[arm] > cut]
    return (sum(1-r["label"] for r in hits), sum(r["label"] for r in hits),
            sum(r["tiny"] for r in hits))


def brute(rows, arm):
    # Include cuts at positives as well. No monotonic pruning, no product DP.
    choices = []
    for product in sorted({r["product"] for r in rows}):
        a = [r for r in rows if r["role"] == "A" and r["product"] == product]
        values = {-math.inf, *(r[arm] for r in a)}
        choices.append({counts(a, arm, t) for t in values})
    return {tuple(map(sum, zip(*z))) for z in itertools.product(*choices)}


class TailCapacity(unittest.TestCase):
    def test_strict_ties_and_fpr_direction(self):
        rows = [item("p", 0, [1.5, 2., 1.5, 3.], role="calibration"),
                item("p", 0, [1.6, 2., 0., 1.]),
                item("p", 1, [1., 2., 2., 1.]),
                item("p", 2, [0., 1., 3., 1.]),
                item("p", 3, [1.4, 2., 0., 1.], 1, True),
                item("p", 4, [1.5, 3., 1., 1.], 1),
                item("p", 5, [2., 1., 0., 1.], 1, True)]
        rows[-1]["group_id"] = rows[-2]["group_id"]
        out = tc.analyze(rows)
        r = one(out["products"], arm="pool69", mode="fixed")
        self.assertEqual((r["q"], r["fp"], r["slack"], r["normal_equal"]), (1, 0, 1, 2))
        self.assertEqual((r["cut_hex"], r["tp"], r["tiny_tp"], r["groups"]), (2.0.hex(), 1, 0, 5))
        b = one(out["products"], arm="r69_mad", mode="fixed")
        self.assertEqual((b["tp"], b["tiny_tp"], b["fp"], b["cal_over"]), (3, 2, 1, 1))
        f = one(out["pairs"], arm="ag_random_16", mode="own", reference="own", metric="fpr")
        self.assertEqual((f["rescued"], f["lost"], f["n"]), (1, 2, 3))
        self.assertAlmostEqual(f["point"], 100/3)
        prev = one(out["pairs"], arm="pool69", mode="fixed", reference="own", metric="recall")
        self.assertEqual((prev["rescued"], prev["lost"]), (1, 1))
        self.assertTrue(all(r["point"] is None and r["reversal"] is None for r in out["omission"]))

    def test_rank_boundaries_and_empty_denominators(self):
        for n in (1, 19, 20, 21, 39, 40):
            rows = [item("p", j, [float(j)]*4, role="calibration") for j in range(n)]
            rows.append(item("p", 0, [100., -1., 0., 1.]))
            rows.append(item("t", 0, [1.]*4, role="calibration", ds="MVTec"))
            rows.append(item("t", 0, [0.]*4, 1, ds="MVTec"))
            out = tc.analyze(rows)
            json.dumps(out, allow_nan=False)
            for r in out["products"]:
                if r["mode"] == "fixed":
                    self.assertEqual(r["cut_hex"], "-inf")
                    self.assertEqual((r["fp"], r["tp"]), (r["normal"], r["positive"]))
                elif r["mode"] == "own" and r["product"] == "p":
                    self.assertEqual(float.fromhex(r["cut_hex"]), n-1-n//20)
                    self.assertEqual((r["cal_over"], r["cal_equal"]), (n//20, 1))
            for v in out["pairs"]:
                self.assertEqual(v["point"] is None, v["n"] == 0)

    def test_priority_and_reallocation(self):
        # One available false alarm. The pool score can buy one tiny hit
        # in x or two other hits in y, but cannot buy both.
        for floor in (1, 2, 3):
            rows = [item(g, 0, [1.]*4, role="calibration") for g in ("x", "y")]
            rows += [item("x", 0, [2., 1., 1., 1.]), item("y", 0, [0., 1., 1., 1.])]
            rows += [item("x" if j == 0 else "y", j+1, [2. if j < floor else 0., 0., 0., 0.],
                          label=1, tiny=j == 0) for j in range(3)]
            out = tc.analyze(rows)
            z = one(out["summary"], arm="pool69", mode="pooled")
            self.assertEqual((z["tp"], z["tiny_tp"]), (1, 1) if floor == 1 else (2, 0))
            self.assertEqual((z["meets_tp"], z["meets"]), (floor <= 2, floor == 1))
            y = one(out["products"], product="y", arm="pool69", mode="pooled")
            self.assertEqual(y["slack"], 0 if floor == 1 else -1)
            diff = one(out["omission"], removed="x", arm="pool69", reference="own", metric="recall")
            self.assertEqual(diff["n"], 2)
            self.assertEqual(diff["point"], -(floor-1)*50)

    def test_exhaustive_global_and_local(self):
        rng = random.Random(42)
        for _ in range(24):
            rows = []
            for g in "abc":
                for j in range(8):
                    values = [rng.choice([-1., 0., 1., math.nextafter(1., 2.), 2.]) for _ in tc.ARMS]
                    rows.append(item(g, j, values, int(2 <= j < 5), j == 3,
                                     role="A" if j < 5 else "calibration"))
            got = tc.analyze(rows)
            self.assertEqual(set(got), set(tc.TABLES))
            self.assertEqual(tc.analyze(rows[::-1]), got)
            target = one(got["summary"], arm="r69_mad", mode="own")
            for arm in tc.ARMS:
                feasible = {v for v in brute(rows, arm) if v[0] <= target["fp"]}
                front = {z for z in feasible if not any(
                    t != z and t[0] <= z[0] and t[1] >= z[1] and t[2] >= z[2] for t in feasible)}
                candidates = [v for v in feasible if v[1] >= target["tp"]]
                best = (max(candidates, key=lambda v: (v[2], v[1], -v[0])) if candidates else
                        max(feasible, key=lambda v: (v[1], v[2], -v[0])))
                table = [z for z in got["frontier"] if z["arm"] == arm]
                self.assertEqual(front, {(v["fp"], v["tp"], v["tiny_tp"]) for v in table})
                pick = one(table, selected=True)
                self.assertEqual((pick["fp"], pick["tp"], pick["tiny_tp"]), best)
                for g in "abc":
                    a = [r for r in rows if r["product"] == g and r["role"] == "A"]
                    for mode in tc.MODES:
                        z = one(got["products"], product=g, arm=arm, mode=mode)
                        self.assertEqual(counts(a, arm, float.fromhex(z["cut_hex"])),
                                         (z["fp"], z["tp"], z["tiny_tp"]))
                        if mode == "fixed":
                            cell = {v for v in brute(a, arm) if v[0] <= z["q"]}
                            self.assertEqual((z["tp"], z["tiny_tp"]),
                                             (max(v[1] for v in cell), max(v[2] for v in cell)))
            for r in got["pairs"]:
                self.assertEqual(sum(r[k] for k in ("rescued", "lost", "both_correct", "both_wrong")), r["n"])
                self.assertEqual(r["hits"]-r["ref_hits"], (r["rescued"]-r["lost"]) *
                                 (-1 if r["metric"] == "fpr" else 1))

    def test_reject_incomplete_or_unsafe_data(self):
        a = item("p", 0, [0.]*4)
        c = item("p", 0, [0.]*4, role="calibration")
        for rows in ([], [a], [c], [a, c, a], [a, dict(c, group_id=a["group_id"])],
                     [a, dict(c, label=1)], [dict(a, tiny=True), c], [dict(a, label=3), c],
                     [dict(a, role="test"), c], [dict(a, pool69=float("nan")), c],
                     [dict(a, Full=math.inf), c], [dict(a, ag_random_16=True), c],
                     [{k:v for k,v in a.items() if k != "pool69"}, c],
                     [a, c, dict(a, id="other", product="x"), dict(c, id="cal", product="x")]):
            with self.assertRaises(ValueError):
                tc.analyze(rows)


if __name__ == "__main__":
    unittest.main()
