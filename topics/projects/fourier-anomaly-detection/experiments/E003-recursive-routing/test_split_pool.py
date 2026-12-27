"""CPU split tests. No predictions or model data required."""
from collections import Counter
import unittest

import split_pool as p


class TestSplit(unittest.TestCase):
    def test_label_boundary(self):
        rows = [dict(size=[100, 100], area=a, micro=m, mask_path="/m", image_path="/i",
                     source="D", category="P", gold=1, group_id="G")
                for a, m in [(24, True), (25, False)]]
        p.enrich(rows)
        self.assertEqual([r["tiny"] for r in rows], [True, False])
        self.assertEqual([r["group_label"] for r in rows], ["tiny+other"] * 2)
        rows[1]["micro"] = True
        with self.assertRaises(ValueError):
            p.enrich(rows)

    def test_mixed_hash_order(self):
        rr = [dict(group_id=str(i), product="p", group_label="normal+tiny", label=y,
                   id=f"{i}-{y}") for i in range(10) for y in (0, 1)]
        first, second = p.split(rr, 30), p.split(rr[::-1], 30)
        self.assertEqual(len(first["B"]), 6)
        for name in ("A", "B"):
            p.check_subset(rr, first[name])
            self.assertEqual(set(p.groups(first[name])), set(p.groups(second[name])))
        self.assertFalse(set(p.groups(first["A"])) & set(p.groups(first["B"])))
        with self.assertRaises(ValueError):
            p.check_subset(rr, first["A"][1:])
        timed = p.latency(rr, 5)
        self.assertEqual(len(timed), 4)
        p.check_subset(rr, timed)

    def test_conflicts(self):
        a, b = [dict(dataset="d", product="p", group_id=k, label=0, sha256=k,
                     pixel_sha=k, split="test", role=k, id=k) for k in ("A", "B")]
        p.isolate({"A": [a], "B": [b]})
        for key in ("id", "group_id", "sha256", "pixel_sha"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.isolate({"A": [a], "B": [{**b, key: a[key]}]})

    def test_sparse(self):
        rows = [dict(group_id=str(i), label=1, tiny=True) for i in range(50)]
        self.assertFalse(p.endpoints(rows)["tiny"]["descriptive_only"])
        self.assertTrue(p.endpoints(rows[1:])["tiny"]["descriptive_only"])
        self.assertIsNone(p.endpoints(rows)["normal"]["single_pp"])


class TestHistorical(unittest.TestCase):
    def test_preview(self):
        pools, report = p.build()
        self.assertEqual({k: len(v) for k, v in pools.items()},
                         dict(A=2381, B=1506, calibration=9840, support=844, scale=52, latency_warm=10,
                              latency_A=200, latency_B=200, smoke=6, regression=72))
        self.assertEqual(report["unique"], dict(ids=14633, group_id=14629, sha256=14633, pixel_sha=14633))
        for ds, ratio, b_tiny in [("VisA", 30, 216), ("MVTec", 50, 63)]:
            stats = report["datasets"][ds]
            self.assertEqual(stats["chosen_B_percent"], ratio)
            self.assertEqual(stats["previews"][str(ratio)]["B"]["tiny"]["n"], b_tiny)
            self.assertEqual(stats["previews"]["30"]["B"]["tiny"]["descriptive_only"], ratio == 50)
        for role in ("A", "B", "calibration", "latency_A", "latency_B"):
            categories = lambda key: {(r["dataset"], r["product"]) for r in pools[key]}
            self.assertEqual(categories(role), categories("support"))
        for role in ("latency_A", "latency_B"):
            self.assertEqual(Counter((r["dataset"], r["label"]) for r in pools[role]),
                             {(ds, y): 50 for ds in p.DATASETS for y in (0, 1)})
        p.check_subset(pools["regression"], pools["smoke"])


if __name__ == "__main__":
    unittest.main()
