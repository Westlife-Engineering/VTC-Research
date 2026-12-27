"""Tiny synthetic tests of R23, including explicit expansion of every bootstrap draw."""
import io
import json
import math
import unittest

import numpy as np

import paired
from swap_blocks import analyze


NEW, OLD = "r23_swap", "c18_p_j"
METRICS = ("tiny_recall", "recall", "fpr")


def fixture(products=(("VisA", "p"),)):
    rows, donors, scores = {}, {}, {OLD: {}, NEW: {}}
    for ds, p in products:
        for role, n in (("A", 10), ("calibration", 20)):
            ids = [f"{ds}_{p}_{role}_{i:02}" for i in range(n)]
            cycles = [[0, 1], [2, 3, 4], [5]] + [[i, i + 1] for i in range(6, n, 2)]
            for c in cycles:
                donors.update({ids[i]: ids[j] for i, j in zip(c, c[1:] + c[:1])})
            for i, sid in enumerate(ids):
                # Members 1 and 2 merge a pair and a three-cycle, including mixed labels.
                label = int(role == "A" and p == "p" and i in (0, 2, 4, 9))
                rows[sid] = dict(id=sid, group_id=ids[1] if i == 2 else sid, dataset=ds,
                                 product=p, role=role, label=label, tiny=bool(label and i == 0))
                if role == "A":
                    old = [20, 18, 19, 20, 21, 20, 17, 19, 21, 20][i]
                    new = [13, 20, 18, 19, 21, 20, 22, 18, 18, 21][i]
                else:
                    old, new = i + 1, 19 - i
                scores[OLD][sid], scores[NEW][sid] = float(old), float(new)
    return rows, donors, scores


def expand(ids, rng, reps):
    # Fixed by construction, independent of the implementation's component finder.
    parts = [ids[:5], [ids[5]]] + [ids[i:i+2] for i in range(6, len(ids), 2)]
    sampled = rng.choice(len(parts), size=(reps, len(parts)))
    return [ids] + [[sid for j in which for sid in parts[j]] for which in sampled]


def naive(rows, scores, reps, seed):
    ids = sorted(rows)
    a, c = (expand([sid for sid in ids if rows[sid]["role"] == role],
                   np.random.default_rng(child), reps)
            for role, child in zip(("A", "calibration"), np.random.SeedSequence(seed).spawn(2)))
    assert len(set(map(len, c))) > 1
    result = {key: [] for key in (*METRICS, NEW, OLD)}
    for query, normal in zip(a, c):
        fired = {}
        for arm in (NEW, OLD):
            cut = sorted(scores[arm][sid] for sid in normal)[math.ceil(.95 * len(normal)) - 1]
            result[arm].append(cut)
            fired[arm] = {sid for sid in query if scores[arm][sid] > cut}
        for key in METRICS:
            chosen = [sid for sid in query if (rows[sid]["tiny"] if key == "tiny_recall"
                      else rows[sid]["label"] == (key == "recall"))]
            if chosen:
                n, o = (sum(sid in fired[arm] for sid in chosen) for arm in (NEW, OLD))
                result[key].append(100 * (n - o) / len(chosen))
    return result


class SwapBlocks(unittest.TestCase):
    def test_expanded_distribution(self):
        rows, donors, scores = fixture()
        report = analyze(rows, donors, scores, reps=181, seed=33)
        json.dumps(report, allow_nan=False)
        pair = report["pairs"][0]
        th = report["products"][0]["thresholds"]
        self.assertEqual((th[OLD]["point"], th[NEW]["point"]), (19, 18))
        self.assertEqual(pair["support"]["recall"]["numerator"], {NEW: 2, OLD: 3})
        for name, values in naive(rows, scores, 181, 33).items():
            got = th[name] if name in th else pair[name]
            self.assertAlmostEqual(got["point"], values[0])
            self.assertEqual(got["valid"], len(values) - 1)
            lo, hi = np.percentile(values[1:], [2.5, 97.5])
            self.assertAlmostEqual(got["lo"], lo)
            self.assertAlmostEqual(got["hi"], hi)
        self.assertLess(pair["tiny_recall"]["valid"], 181)
        self.assertEqual(pair["support"]["tiny_recall"]["changed_blocks"], 1)
        self.assertEqual(pair["support"]["recall"]["block_sizes"], {"1": 1, "3": 1})
        self.assertAlmostEqual(pair["support"]["recall"]["effective_blocks"], 1.6)
        a, c = report["totals"]
        self.assertEqual((a["groups"], a["blocks"], a["largest"]), (9, 4, 5))
        self.assertEqual(c["block_sizes"], {"1": 1, "2": 7, "5": 1})
        self.assertEqual(c["cycle_sizes"], {"1": 1, "2": 8, "3": 1})
        reverse = lambda d: dict(reversed(list(d.items())))
        self.assertEqual(report, analyze(reverse(rows), reverse(donors),
                         {k: reverse(v) for k, v in reversed(list(scores.items()))}, 181, 33))

    def test_plan_point_identity(self):
        rows, donors, scores = fixture([("VisA", "p"), ("VisA", "q"), ("MVTec", "q")])
        report = analyze(rows, donors, scores)
        json.dumps(report, allow_nan=False)
        self.assertEqual((report["resamples"], report["seed"]), (2000, 42))
        pred = {arm: {i: (x, "L", 0, 1, 1) if rows[i]["role"] == "A" else x
                      for i, x in vals.items()} for arm, vals in scores.items()}
        d = dict(arms=[OLD, NEW], pairs=[[NEW, OLD]])
        main, _ = paired.quality(rows, pred, d, io.StringIO())
        self.assertEqual(len(report["pairs"]), 2)
        for got in report["pairs"]:
            plan = next(x for x in main["pairs"] if x["dataset"] == got["dataset"])
            self.assertEqual(plan["transitions"], got["transitions"])
            for key in METRICS:
                self.assertEqual(got[key]["point"], plan[key]["point"])
        self.assertEqual(report["pairs"][0]["tiny_recall"],
                         dict(point=None, lo=None, hi=None, valid=0))

    def test_single_block(self):
        rows, donors, scores = fixture()
        for r in rows.values():
            r["group_id"] = r["role"]
        result = analyze(rows, donors, scores, 8)
        self.assertTrue(all(t["variable_blocks"] == 0 for t in result["totals"]))
        for k in METRICS:
            s = result["pairs"][0][k]
            self.assertEqual(s["point"], s["lo"])
            self.assertEqual(s["lo"], s["hi"])

    def test_invalid(self):
        def corrupt(change):
            rows, donors, scores = fixture([("VisA", "p"), ("VisA", "q")])
            one, two = "VisA_p_A_00", "VisA_p_A_01"
            if change in ("role", "product"):
                other = "VisA_p_calibration_00" if change == "role" else "VisA_q_A_00"
                donors[one], donors[other] = donors[other], donors[one]
            elif change == "duplicate":
                donors[one] = donors[two]
            elif change == "branch":
                rows[one]["branch"], rows[two]["branch"] = "H", "L"
            elif change == "group":
                rows[one]["group_id"] = rows["VisA_p_calibration_00"]["group_id"]
            elif change == "bad_cal":
                rows["VisA_p_calibration_00"]["label"] = 1
            elif change == "bad_split":
                rows[one]["role"] = "other"
            elif change == "nonfinite":
                scores[OLD][one] = float("inf")
            elif change == "missing":
                scores[NEW].pop(one)
            else:
                scores["third"] = scores[OLD]
            return rows, donors, scores
        for k in ("role", "product", "duplicate", "branch", "group", "bad_cal", "bad_split",
                  "nonfinite", "missing", "extra"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                analyze(*corrupt(k), reps=2)
