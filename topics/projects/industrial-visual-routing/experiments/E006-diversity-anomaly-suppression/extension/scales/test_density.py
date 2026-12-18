"""Synthetic CPU checks for the dense neighbor grid and archive comparison."""

import csv
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import density
import neighbor_path
import test_neighbor_path


class DensityTests(unittest.TestCase):
    def test_grid_is_the_sorted_bounded_union(self):
        width = 31 * density.CELLS
        independent = {
            *neighbor_path.levels(width), *range(1, 17), 20, 24, 48, 64, 96, 128, 192,
            256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
            *(width * j // 32 for j in range(1, 33)),
            *(width - d for d in (1, 2, 4, 8, 16, 32, 64, 128)),
        }
        self.assertEqual(density.levels(width), tuple(sorted(independent)))
        self.assertEqual(density.levels(7), tuple(range(1, 8)))
        self.assertEqual(density.levels(1), (1,))
        with self.assertRaises(ValueError):
            density.levels(0)

    def test_terminal_suffix_only_counts_contiguous_grid_tail(self):
        neighbors = [1, 3, 7, 11, 19]
        same_order, same_set = [1, 0, 1, 0, 1], [1, 0, 1, 1, 1]
        trace = [dict(neighbors=k, endpoint_same_order=o, endpoint_same_set=s)
                 for k, o, s in zip(neighbors, same_order, same_set)]
        result = density.terminal_suffix(trace)
        self.assertEqual(
            (result["order_suffix_first_k"], result["order_suffix_levels"], result["order_suffix_last_mismatch_k"]),
            (19, 1, 11),
        )
        self.assertEqual(
            (result["set_suffix_first_k"], result["set_suffix_levels"], result["set_suffix_last_mismatch_k"]),
            (7, 3, 3),
        )
        self.assertEqual(result["set_suffix_first_fraction"], 7 / 19)
        one = density.terminal_suffix(trace[-1:])
        self.assertEqual(one["order_suffix_levels"], 1)
        self.assertIsNone(one["order_suffix_last_mismatch_k"])

    def test_original_scan_orders_gpu_anchors_and_global_mean_match(self):
        x, bank, a0, _, anchors, former = test_neighbor_path.NeighborPathTests.fixture()
        old = neighbor_path.scan_image(x, bank, a0, True, anchors, former)
        new = density.scan_image(x, bank, a0, anchors)
        by_key = {(r["family"], r["neighbors"]): r for r in new["scan"]}
        self.assertEqual(len(by_key), 2 * len(density.levels(len(bank))))
        self.assertGreater(len(new["scan"]), len(old["scan"]))
        for row in old["scan"]:
            self.assertEqual(row["order_sha256"], by_key[row["family"], row["neighbors"]]["order_sha256"])
        self.assertEqual(new["anchors"], old["anchors"])
        self.assertEqual(len(new["suffix"]), 2)
        new_g = {k: v for k, v in new["global_mean"][0].items() if k != "global_order_sha256"}
        self.assertEqual(new_g, old["global_mean"][0])

    def test_old_expected_scope_has_all_a1_and_only_first_four_d1(self):
        refs = [{"id": str(i)} for i in range(6)]
        products = {("Set", "widget"): refs}
        index = {f"Set/widget/{i}": {"sha": f"row{i}"} for i in range(6)}
        expected = density.expected_old(products, index)
        for family, wanted in (("A1", set(range(6))), ("D1", set(range(4)))):
            present = {key[2] for key in expected if key[3] == family}
            self.assertEqual(present, wanted)
        d1_identity = expected["Set", "widget", 3, "D1", 1]
        self.assertEqual(d1_identity, ("3", "row3", 5 * density.CELLS, "first_4_per_product"))

    @staticmethod
    def synthetic_rows():
        a1 = dict(dataset="Set", category="widget", image=0, id="image0", row_sha256="f" * 64,
                  family="A1", neighbors=1, n_bank=576, sample=density.SAMPLE, order_sha256="a" * 64)
        d1 = dict(**{**a1, "family": "D1", "sample": "first_4_per_product", "order_sha256": "b" * 64})
        expected = {density._row_key(row): (row["id"], row["row_sha256"], row["n_bank"], row["sample"])
                    for row in (a1, d1)}
        return [a1, d1], expected

    def read_old(self, rows, expected):
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        buffer.seek(0)
        with patch.object(Path, "open", return_value=buffer):
            return density.old_scan(Path("synthetic_scan.csv"), expected)

    def test_order_hash_join_records_both_hashes_and_changed_value(self):
        rows, expected = self.synthetic_rows()
        old = self.read_old(rows, expected)
        new = [dict(**{**rows[0], "order_sha256": "c" * 64}),
               dict(**{**rows[1], "sample": density.SAMPLE}),
               dict(**{**rows[0], "neighbors": 2})]
        records = list(density.compare_orders(new, old, {("Set", "widget", 0)}))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["old_order_sha256"], "a" * 64)
        self.assertEqual(records[0]["new_order_sha256"], "c" * 64)
        self.assertEqual(records[0]["order_sha_match"], 0)
        self.assertEqual(records[1]["order_sha_match"], 1)
        self.assertEqual(records[1]["old_sample"], "first_4_per_product")
        self.assertEqual(records[1]["sample"], density.SAMPLE)
        self.assertEqual(list(density.compare_orders([], old, set())), [])

    def test_archive_comparison_rejects_duplicate_missing_and_wrong_identity(self):
        rows, expected = self.synthetic_rows()
        for corrupt in ([rows[0]], [*rows, rows[0]], [rows[0], dict(**{**rows[1], "id": "wrong"})]):
            with self.assertRaisesRegex(ValueError, "old scan"):
                self.read_old(corrupt, expected)
        old = self.read_old(rows, expected)
        selected = {("Set", "widget", 0)}
        with self.assertRaisesRegex(ValueError, "missing shared"):
            list(density.compare_orders(rows[:1], old, selected))
        with self.assertRaisesRegex(ValueError, "duplicate dense"):
            list(density.compare_orders([*rows[:1], *rows], old, selected))
        with self.assertRaisesRegex(ValueError, "new scan identity"):
            list(density.compare_orders([dict(**{**rows[0], "n_bank": 577})], old, selected))


if __name__ == "__main__":
    unittest.main()
