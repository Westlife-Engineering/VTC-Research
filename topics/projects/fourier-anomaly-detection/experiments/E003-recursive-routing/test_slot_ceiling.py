"""D75 CPU-only synthetic checks, including exhaustive donor combinations."""
from copy import deepcopy
from itertools import combinations
import json
import unittest
from unittest.mock import patch

import numpy as np

import slot_ceiling as sc


def brute(nn, n, cells, cap):
    """Count multiplicities by explicit membership in every feasible set."""
    rows = [int(i) for i in nn.ravel()]
    owners = [i // cells for i in rows]

    def maximize(sequence, size, count):
        return max(sum(i in subset for i in sequence) for subset in combinations(range(size), count))

    return (len(set(owners)), len(set(rows)), maximize(owners, n, cap),
            maximize(rows, n*cells, cap*cells))


def sample(group, size="tiny", role="A"):
    return dict(group_id=group, role=role, label=int(size != "normal"), tiny=size == "tiny")


IDX = dict(random=[0, 1], cover=[1, 2], identity=[0, 2], direction=[2, 3])


class SlotCeiling(unittest.TestCase):
    def test_exhaustive_small_including_ties(self):
        rng = np.random.default_rng(42)
        for _ in range(12):
            nn = np.stack([rng.permutation(12)[:3] for _ in range(3)]).astype(np.int64)
            sc.validate_nn(nn, 4, 3, 3)
            for d in (1, 3):
                freq, metrics = sc.votes(nn, 4, d, IDX, 3, 2)
                self.assertEqual(metrics[:4], brute(nn[:, :d], 4, 3, 2))
                self.assertEqual(freq.sum(), 3*d)
                for j, name in enumerate(sc.STATIC):
                    self.assertEqual(metrics[4+j], sum(int(x)//3 in IDX[name] for x in nn[:, :d].ravel()))

    def test_repeated_slots_and_independent_first(self):
        # Most votes are on donor 0 but the first neighbor always uses donor 3.
        nn = np.array([[11, 0, 1], [10, 0, 2], [9, 0, 1]], dtype=np.int64)
        freq, v = sc.votes(nn, 4, 3, IDX, 3, 2)
        self.assertEqual((freq[0], freq[1]), (3, 2))
        self.assertEqual(v[:4], (2, 6, 9, 9))
        self.assertEqual(v[4:], (6, 0, 6, 3))
        first = sc.votes(nn, 4, 1, IDX, 3, 2)[1]
        self.assertEqual(first, (1, 3, 3, 3, 0, 0, 0, 3))
        self.assertEqual(sc.ceiling(freq, 3, 1)[2], 6)
        self.assertEqual(sc.ceiling(sc.votes(nn, 4, 1, IDX, 3, 2)[0], 3, 1)[2], 3)

    def test_fixed_is_not_sum_of_image_optima(self):
        # Each image uses only three rows but the product needs four donor images.
        a = np.tile([0, 1, 3], (3, 1)).astype(np.int64)
        b = np.tile([6, 9, 10], (3, 1)).astype(np.int64)
        data = [(sample("g1"), "L", a), (sample("g1"), "H", b),
                (sample("g2", "normal"), "L", a),
                (sample("g3", "normal", "calibration"), "L", b)]
        table = sc.product_stats(data, 4, IDX, 3, 2, 3)
        key = ("A", "tiny", "all", 3)
        self.assertEqual(table[key][1], brute(np.vstack([a, b]), 4, 3, 2))
        out = {r["method"]: r for r in sc.summarize([table], key, 3)}
        self.assertEqual(out["image_bank"]["retained"], 18)
        self.assertEqual(out["fixed_bank"]["retained"], 12)
        self.assertEqual(out["fixed_rows"]["retained"], 18)
        self.assertEqual(out["random"]["retained"], 9)
        self.assertEqual(out["fixed_bank"]["groups"], 1)
        self.assertEqual(out["fixed_bank"]["images"], 2)
        self.assertEqual(out["fixed_bank"]["fixed_need_images"], 4)
        self.assertEqual(out["fixed_rows"]["fixed_need_rows"], 6)
        self.assertIsNone(out["fixed_bank"]["complete_images"])
        self.assertEqual(out["image_rows"]["complete_images"], 2)
        self.assertEqual(out["image_rows"]["need_rows_p95"], 3)
        self.assertEqual(table["A", "anomaly", "all", 3][1], table[key][1])
        self.assertEqual(table["A", "all", "all", 3][1], brute(np.vstack([a, b, a]), 4, 3, 2))
        self.assertEqual(table["calibration", "all", "L", 3][1], brute(b, 4, 3, 2))
        self.assertNotIn(("calibration", "normal", "all", 3), table)

    def test_pool_products_and_empty_cells(self):
        n = 12
        ids = {k: list(range(8)) for k in sc.STATIC}
        left = np.tile(np.arange(10, dtype=np.int64), (576, 1))
        # 5760 different rows on 10 donors. At least 1152 slots must be lost.
        right = np.arange(5760, dtype=np.int64).reshape(576, 10)
        one = sc.product_stats([(sample("a"), "L", left)], n, ids)
        two = sc.product_stats([(sample("b"), "L", right), (sample("c"), "L", right)], n, ids)
        products, datasets = sc.tables({("X", "widget"): one, ("Y", "widget"): two})
        self.assertEqual(len(products), 2*len(sc.STRATA)*len(sc.METHODS))
        results = {(r["dataset"], r["branch"], r["neighbors"], r["method"]): r for r in datasets
                   if r["size"] == "all" and r["role"] == "A"}
        row = results["ALL", "L", 10, "fixed_rows"]
        self.assertEqual((row["images"], row["slots"], row["replaced"]), (3, 3*5760, 2*1152))
        self.assertEqual(row["fixed_need_rows"], 5770)
        self.assertEqual(row["fixed_need_images"], 11)
        self.assertEqual(row["need_rows_p50"], 5760)
        self.assertEqual(row["complete_products"], 1)
        self.assertEqual(results["Y", "L", 1, "image_rows"]["retained_rate"], 1.)
        self.assertIsNone(results["ALL", "H", 10, "image_bank"]["retained_rate"])
        self.assertEqual(results["ALL", "H", 10, "image_bank"]["products"], 0)
        json.dumps(datasets, allow_nan=False)

    def test_invalid_neighbors_and_indices(self):
        nn = np.arange(9, dtype=np.int64).reshape(3, 3)
        for bad in (nn.astype(np.int32), nn[:2], -nn, nn + 10, np.zeros_like(nn)):
            with self.assertRaises(ValueError):
                sc.validate_nn(bad, 4, 3, 3)
        for bad in ([0, 0], [1, 0], [0, 4], [True, 2]):
            with self.assertRaises(ValueError):
                sc.product_stats([], 4, dict(IDX, random=bad), 3, 2, 3)

    def test_cache_binding(self):
        a = np.ones(576, np.float32)
        nn = np.arange(5760, dtype=np.int64).reshape(576, 10)
        ref = dict(branch="L", merger=sc.array_sha(a), order=sc.array_sha(np.arange(192, dtype=np.int64)),
                   full_nn=sc.array_sha(nn), short_ids=list(range(8)))
        indices = dict(random=ref["short_ids"])
        sc.verify_cache(a, nn, ref, indices)
        for key in ("order", "merger", "full_nn", "short_ids"):
            with self.assertRaises(ValueError):
                sc.verify_cache(a, nn, dict(ref, **{key: "wrong"}), indices)
        with self.assertRaises(ValueError):
            sc.verify_cache(a, nn[:, ::-1], ref, indices)
        # Original H has no independent full_nn fingerprint from R27.
        high = dict(ref, branch="H")
        del high["full_nn"]
        sc.verify_cache(a, nn, high, indices)

    def test_prediction_lineage(self):
        sid = "one"
        sig = dict(n=576, grid=[24, 24], text_rows=37, visual_hash="v", position_hash_full="p",
                   ids_hash="i", mask_hash="m")
        item = dict(id=sid, role="A", sha256="img")
        cache = {sid: dict(id=sid, image="img", signature=sig)}
        order = list(range(192))
        row = dict(**sig, **item, k=192, order=order, maps_sha="map", merger_sha="map", gram_sha="gram",
                   gate_arm="e17_p_no_mean", branch="L", action="X_RO_2_FO", x=None, steps=192,
                   signals=dict(gate_value=0.), original_sha=sc.array_sha(np.asarray(order, np.int64)),
                   full_nn="neighbors", short_ids=list(range(8)))
        db = {tag: [dict(row, arm=name) for name in names] for tag, names in sc.PRED.items()}
        runs = {tag: (None, {"config": {"arms": names}}, None, tag) for tag, names in sc.PRED.items()}
        with patch.object(sc, "records", side_effect=lambda key: db[key]):
            self.assertEqual(sc.anchors(runs, {sid: item}, cache)[sid]["full_nn"], "neighbors")
            orig = db["R27"][0]
            for k in ("original_sha", "role", "visual_hash", "maps_sha"):
                db["R27"][0] = dict(orig, **{k: "wrong"})
                with self.assertRaises(ValueError):
                    sc.anchors(runs, {sid: item}, cache)
            db["R27"] = [orig, deepcopy(orig)]
            with self.assertRaises(ValueError):
                sc.anchors(runs, {sid: item}, cache)


if __name__ == "__main__":
    unittest.main()
