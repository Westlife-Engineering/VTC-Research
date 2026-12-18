"""Small CPU fixtures for the normal neighbor path."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import geometry
import neighbor_path as path
import routes


class NeighborPathTests(unittest.TestCase):
    def test_neighbor_counts_are_product_specific_and_deduplicated(self):
        self.assertEqual(path.levels(1), (1,))
        self.assertEqual(path.levels(8), (1, 2, 4, 5, 6, 7, 8))
        width = 31 * 576
        values = path.levels(width)
        self.assertEqual(values, tuple(sorted(set(values))))
        self.assertEqual(values[-2:], (width - 1, width))
        self.assertTrue(set(path.FIXED) <= set(values))
        self.assertTrue({width * p // q for p, q in path.FRACTIONS} <= set(values))
        self.assertNotIn(8192, path.levels(11 * 576))
        with self.assertRaises(ValueError):
            path.levels(0)

    def test_exact_fp32_neighbor_order_with_cancellation_and_chunk_boundaries(self):
        bank = np.array([[1, 1], [2.0**-24, 1], [-1, -1], [2.0**-24, -1]], dtype=np.float32)
        order = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [3, 0, 1, 2]], dtype=np.int64)
        counts = (1, 2, 3, 4)
        expected = {}
        running = np.zeros((len(order), bank.shape[1]), dtype=np.float32)
        for j in range(order.shape[1]):
            running += bank[order[:, j]]
            expected[j + 1] = running / np.float32(j + 1)
        for block in (1, 2, 3, 64):
            with self.subTest(block=block):
                result = path.ordered_centers(bank, order, counts, block=block)
                for k in counts:
                    np.testing.assert_array_equal(result[k], expected[k])
                self.assertNotEqual(result[4][0, 0], result[4][1, 0])
        for block in (1, 2, 3, 64):
            result = path.ordered_centers(bank, order, (4,), block=block)
            np.testing.assert_array_equal(result[4], expected[4])

    def test_trace_separates_same_set_from_same_order(self):
        st = np.array([0, 1, 2])
        orders = {1: st, 2: np.array([1, 0, 2]), 3: np.array([1, 0, 3])}
        first, second, last = list(path.trace_path(orders, st))
        self.assertIsNone(first["previous_k"])
        self.assertIsNone(first["previous_same_order"])
        self.assertEqual(second["previous_k"], 1)
        self.assertEqual(second["previous_same_set"], 1)
        self.assertEqual(second["previous_same_order"], 0)
        self.assertEqual(second["previous_first_different_step"], 1)
        self.assertEqual(last["previous_different_cells"], 1)
        self.assertEqual(last["endpoint_same_order"], 1)
        self.assertEqual(last["st_different_cells"], 1)

    @staticmethod
    def fixture():
        rng = torch.Generator().manual_seed(18)
        feature = torch.randn(routes.CELLS, 6, generator=rng)
        x = torch.nn.functional.normalize(feature)
        bank = torch.nn.functional.normalize(torch.randn(37, 6, generator=rng))
        values, ids = (1 - (x @ bank.T).clamp(-1, 1)).sort(dim=1, stable=True)
        a0 = values[:, 0].numpy()
        gram, distance, anomaly = routes._image_scores(x @ x.T, a0)
        st = routes._trajectory(gram, distance, anomaly, k=routes.BUDGET)[0]
        an = routes._stable_top(anomaly, routes.BUDGET)
        original = np.sort(anomaly, kind="stable")
        paths = {"A1": {}, "D1": {}}
        for k in path.levels(len(bank)):
            signal = routes._rank_scale(values[:, :k].mean(dim=1).numpy(), original, anomaly)[0]
            paths["A1"][k] = routes._trajectory(gram, distance, signal, k=routes.BUDGET)[0]
        total = torch.zeros_like(x)
        for i, rows in enumerate(ids.unbind(dim=1), start=1):
            total.add_(bank.index_select(0, rows))
            if i in paths["A1"]:
                residual = geometry.directions(x, total / i, 1.0)
                paths["D1"][i] = routes._trajectory(gram, distance, anomaly, k=routes.BUDGET, residual=residual)[0]
        former = {}
        for family, axis, counts in (("A1", "A1", geometry.NEIGHBORS), ("D1", "D1_wide", geometry.WIDE)):
            prior = None
            for k in counts:
                if k not in paths[family]:
                    prior = None
                    continue
                order = paths[family][k]
                former[axis, k] = dict(changed_base=geometry.change(order, st), changed_top=geometry.change(order, an),
                                       changed32=geometry.change(order[:32], st[:32]),
                                       changed64=geometry.change(order[:64], st[:64]))
                if prior is not None:
                    positions = np.flatnonzero(order != prior)
                    former[axis, k].update(changed_prior=geometry.change(order, prior),
                                           first_change=int(positions[0]) + 1 if len(positions) else routes.BUDGET + 1)
                prior = order
        anchors = {"ST": {"selection_order": st.tolist()}}
        anchors.update({f"D1_neighbors_{k}": {"selection_order": paths["D1"][k].tolist()} for k in (5, 10)})
        return x, bank, a0, paths, anchors, former

    def test_cpu_paths_match_legacy_operators_and_anchor_schema(self):
        x, bank, a0, expected, anchors, former = self.fixture()
        results = path.scan_image(x, bank, a0, True, anchors, former)
        for row in results["scan"]:
            known = expected[row["family"]][row["neighbors"]]
            self.assertEqual(row["order_sha256"], path._order_hash(known))
        self.assertTrue(results["geometry"])
        self.assertTrue(all(row["all_metrics_match"] for row in results["geometry"]))
        self.assertTrue(all(row["same_order"] for row in results["anchors"]))
        self.assertEqual(len(results["global_mean"]), 1)
        self.assertEqual(results["global_mean"][0]["neighbors"], len(bank))

    def test_a1_only_path_does_not_accumulate_d1(self):
        x, bank, a0, _, anchors, former = self.fixture()
        with patch.object(path, "ordered_centers", side_effect=AssertionError("D1 must remain unsampled")):
            result = path.scan_image(x, bank, a0, False, anchors, former)
        self.assertEqual({r["family"] for r in result["scan"]}, {"A1"})
        self.assertEqual([r["arm"] for r in result["anchors"]], ["ST"])
        self.assertEqual(result["global_mean"], [])
        with self.assertRaisesRegex(Exception, "differs from GPU A0"):
            path.scan_image(x, bank, np.zeros_like(a0), False, anchors, former)

    def test_geometry_reports_archived_disagreement_without_erasing_it(self):
        _, _, _, order, anchors, former = self.fixture()
        st = np.asarray(anchors["ST"]["selection_order"], dtype=np.int64)
        former["A1", 1]["changed_base"] += 1 / routes.BUDGET
        an = np.arange(routes.BUDGET, dtype=np.int64)
        rows = list(path.geometry_compatibility(order, st, an, former))
        first = next(row for row in rows if (row["family"], row["neighbors"]) == ("A1", 1))
        self.assertEqual(first["st_cells_delta"], -1)
        self.assertEqual(first["all_metrics_match"], 0)

    def test_public_summaries_only_pool_matching_sample_and_bank_width(self):
        common = dict(dataset="D", sample="all_normal_images", family="A1", neighbors=10)
        rows = [dict(**common, category="x", n_bank=12, st_same_set=1),
                dict(**common, category="y", n_bank=12, st_same_set=0),
                dict(**common, category="z", n_bank=22, st_same_set=1),
                dict(**{**common, "family": "D1", "sample": "first_4_per_product"},
                     category="x", n_bank=12, st_same_set=1)]
        summaries = list(path.summarize(rows, ("sample", "family", "n_bank", "neighbors")))
        dataset = {(r["family"], r["n_bank"]): r for r in summaries if r["category"] == "ALL"}
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset["A1", 12]["images"], 2)
        self.assertEqual(dataset["A1", 12]["st_same_set_count"], 1)
        self.assertEqual(dataset["A1", 12]["st_same_set_mean"], 0.5)
        self.assertEqual(dataset["A1", 22]["images"], 1)
        self.assertEqual(dataset["D1", 12]["images"], 1)


if __name__ == "__main__":
    unittest.main()
