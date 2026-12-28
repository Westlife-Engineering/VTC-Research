"""CPU timing panel and artificial clocks. No inference, annotations outside dev1/2, or GPU."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lt.timing_panel import (FIELDS, LOCKS, PANEL_SHA, arm_order, manifest_sha,
                             paired_latency, timing_panel)


class TimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warm, cls.rows, cls.sha = timing_panel()
        cls.qids = [r["questions"][r["field"]]["question_id"] for r in cls.rows]

    def test_identity(self):
        self.assertEqual(self.sha, PANEL_SHA)
        self.assertEqual(len({r["group_id"] for r in self.warm + self.rows}), 208)
        self.assertEqual(len({r["image_sha256"] for r in self.warm + self.rows}), 208)
        self.assertEqual(len(self.qids), 192)
        self.assertEqual(len(set(self.qids)), 192)
        self.assertNotEqual(manifest_sha(self.warm,self.rows[::-1]), self.sha)
        sources = {}
        for panel in LOCKS:
            with (Path(os.environ["LT_ROOT"])/f"manifests/{panel}.jsonl").open() as stream:
                for r in map(json.loads,stream):
                    sources[panel,r["group_id"]] = r
        for r in self.warm + self.rows:
            self.assertEqual(r, dict(sources[r["panel"],r["group_id"]], field=r["field"], panel=r["panel"]))
        with TemporaryDirectory() as folder:
            (Path(folder)/"dev1.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "unlocked"):
                timing_panel(folder)

    def test_balance(self):
        for rows, count in ((self.warm,4),(self.rows,48)):
            self.assertEqual([r["field"] for r in rows], list(FIELDS)*count)
            self.assertEqual(Counter(r["panel"] for r in rows), dict(dev1=2*count,dev2=2*count))
            for f in FIELDS:
                self.assertEqual(Counter(r["visibility"] for r in rows if r["field"]==f),
                                 dict(normal=count//4,visible=count//2,invisible=count//4))
        self.assertEqual(len({r["category"] for r in self.warm}),16)
        self.assertEqual(sorted(Counter(r["camera"] for r in self.warm).values()),[3,3,3,3,4])
        self.assertEqual(sorted(Counter(r["camera"] for r in self.rows).values()),[38,38,38,39,39])
        for p in LOCKS:
            for f in FIELDS:
                sub = [r for r in self.rows if r["panel"]==p and r["field"]==f]
                self.assertEqual(len({r["category"] for r in sub}),24)
                self.assertEqual(Counter(r["visibility"] for r in sub),dict(normal=6,visible=12,invisible=6))
        for f in FIELDS:
            self.assertEqual(sorted(Counter(r["camera"] for r in self.rows if r["field"]==f).values()),
                             [9,9,10,10,10])

    def test_schedule(self):
        for n in (2,3,4,6,8):
            arms = tuple(range(n))
            for rep in range(3):
                orders = [arm_order(arms,i,rep) for i in range(192)]
                for order in orders:
                    self.assertEqual(sorted(order), list(arms))
                for j in range(4):
                    for pos in range(n):
                        counts = Counter(o[pos] for o in orders[j::4])
                        self.assertEqual(set(counts.values()), {48//n})
                adjacency = Counter((a,b) for o in orders for a,b in zip(o,o[1:]))
                self.assertEqual(len(adjacency), n*(n-1))
                self.assertEqual(set(adjacency.values()), {192//n})
            for i in range(192):
                for arm in arms:
                    ranks = {arm_order(arms,i,rep).index(arm) for rep in range(3)}
                    self.assertEqual(len(ranks),min(3,n))
        with self.assertRaises(ValueError):
            arm_order(["full"], 0, 3)

    def clocks(self):
        labels = ("full","same","half")
        return labels, {(q,r,a):(i*3+r+1)*(0.5 if a=="half" else 1.)
                        for i,q in enumerate(self.qids) for r in range(3) for a in labels}

    def test_pooled_clocks(self):
        labels, times = self.clocks()
        result = paired_latency(self.rows, labels, times)
        self.assertEqual(result["groups"],192)
        self.assertEqual(result["requests_per_arm"],576)
        for row in result["rows"]:
            expected = 288.5 if row["percentile"]=="p50" else 547.25
            ratio = 2. if row["arm"]=="half" else 1.
            self.assertEqual(row["ms"],expected/ratio)
            for key in ("speedup", "speedup_lo", "speedup_hi"):
                self.assertEqual(row[key],ratio)
            if ratio == 1.:
                self.assertEqual([row[k] for k in ("delta_ms","delta_ms_lo","delta_ms_hi")],[0.]*3)
        json.dumps(result, allow_nan=False)

    def test_cluster_resampling(self):
        labels,times = self.clocks()
        result = paired_latency(self.rows, labels, times, draws=73,seed=11)
        rng = np.random.default_rng(11)
        lower = []
        for _ in range(73):
            ids = rng.integers(192,size=192)
            block = sorted(times[self.qids[i],rep,"full"] for i in ids for rep in range(3))
            lower.append((block[287]+block[288])/2)
        self.assertAlmostEqual(result["rows"][0]["ms_lo"],np.percentile(lower,2.5))

    def test_missing(self):
        labels,times = self.clocks()
        k = next(iter(times))
        for bad in (None, 0, -1, float("nan"), True):
            with self.assertRaises(ValueError):
                paired_latency(self.rows,labels,times|{k:bad})
        del times[k]
        with self.assertRaisesRegex(ValueError,"missing"):
            paired_latency(self.rows,labels,times)
        times[self.qids[0],3,"full"] = 1
        with self.assertRaisesRegex(ValueError,"unexpected"):
            paired_latency(self.rows,labels,times)
