"""Regression tests for independent expert evidence and shared cost reconstruction."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from common6 import hashfile
from expert_ledger6 import _audit_arrays, _bank_rows, _cost_rows, _expected_jobs, _interval_seconds, _outputs, tables


class ExpertLedgerTests(unittest.TestCase):
    def test_independent_readouts_and_order_ties(self):
        patchcore = np.zeros((28, 28, 5), dtype=np.float32)
        patchcore[0, 27] = (1, 1, 1, 1, 1)
        patchcore[27, 0] = (0, 1, 2, 3, 4)
        dino = np.zeros((48, 48), dtype=np.float32)
        dino[4, 44] = dino[5, 47] = 0.5
        scores, heatmaps, orders = _outputs(patchcore, dino)
        self.assertEqual(scores, {"PatchCore224": 1., "AnomalyDINO672": 1. / 23})
        self.assertEqual(orders["pc_map_1"][0], 23)
        self.assertEqual(orders["pc_map_5"][0], 552)
        self.assertEqual(orders["dino192"][:3].tolist(), [70, 71, 0])
        self.assertAlmostEqual(heatmaps["pc_map_5"][23, 0], 2 * (24 / 28)**2)
        patchcore[0, 0, 0] = 5
        with self.assertRaisesRegex(ValueError, "distance grid"):
            _outputs(patchcore, dino)

    def test_payload_replay_detects_order_and_neighbor_drift_even_with_fresh_hash(self):
        patchcore = np.zeros((28, 28, 5), dtype=np.float32)
        dino = np.zeros((48, 48), dtype=np.float32)
        scores, heatmaps, orders = _outputs(patchcore, dino)
        arrays = dict(pc_neighbors=patchcore, dino_raw=dino,
                      pc_neighbor_ids=np.zeros_like(patchcore, dtype=np.int32),
                      dino_neighbor_ids=np.zeros_like(dino, dtype=np.int32))
        arrays.update({arm + "_heatmap": array for arm, array in heatmaps.items()})
        arrays.update({arm + "_order": row.astype(np.int32) for arm, row in orders.items()})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "query.npz"

            def validate():
                np.savez(path, **arrays)
                _audit_arrays(path, {"npz": {"sha256": hashfile(path)}, "scores": scores},
                              {"patchcore": [5, 1024], "dino": [2, 384]})

            validate()
            arrays["pc_map_5_order"] = arrays["pc_map_5_order"][::-1]
            with self.assertRaisesRegex(ValueError, "selector replay"):
                validate()
            arrays["pc_map_5_order"] = arrays["pc_map_5_order"][::-1]
            arrays["pc_neighbor_ids"][0, 0, 0] = 5
            with self.assertRaisesRegex(ValueError, "neighbor address"):
                validate()

    def test_parallel_process_seconds_and_elapsed_wall_are_distinct(self):
        self.assertEqual(_interval_seconds([(1, 6), (4, 12), (2, 4), (14, 16)]), 13)
        self.assertEqual(_interval_seconds([]), 0.)
        bank_timing = {
            "wall": 15., "dino_reference_encode": 10., "dino_index": 1.,
            "patchcore_reference_encode": 2., "patchcore_index": 1.,
        }
        banks = {"surface": {
            "sha256": "bank", "binding_sha256": "refs", "path": "bank.json",
            "references": [dict(id="reference")], "shapes": {"dino": [2304, 384], "patchcore": [78, 1024]},
            "files": {key: {"bytes": 1, "sha256": key} for key in
                      ("dino.index", "patchcore.index", "patchcore_coreset_rows.npy")},
            "timings_s": bank_timing,
        }}
        timing = dict(load_rgb=0.2, patchcore_encode=1., patchcore_search=0.5, dino_encode=3.,
                      dino_search=2., map_select_readout=0.1, total_with_output=7.)
        queries = {str(i): dict(product="surface", source=source, timings=timing)
                   for i, source in enumerate(("pilot", "formal", "formal"))}
        shard = dict(category="surface", bank_reused=True, worker_wall_s=14.,
                     model_load_worker_s=2., bank_open_worker_s=1., upstream_regression_worker_s=0.,
                     query_output_bytes=10)
        shards = [dict(shard, source_phase="dev", run_id="formal"),
                  dict(shard, source_phase="smoke", run_id="pilot", bank_reused=False,
                       upstream_regression_worker_s=3., worker_wall_s=18.)]
        attempt = dict(category="surface", source_phase="dev", launch_sha256="sha")
        attempts = [dict(attempt, start_utc_unix_s=20, end_utc_unix_s=34, rc=0, worker_wall_s=14),
                    dict(attempt, start_utc_unix_s=30, end_utc_unix_s=34, rc=1, worker_wall_s=4),
                    dict(attempt, start_utc_unix_s=None, end_utc_unix_s=None, rc=None, worker_wall_s=None,
                         launch_sha256=None)]
        bank_rows = _bank_rows("KSDD2", "dev", banks, shards)
        phase, backbone, arm = _cost_rows({"phase": "dev", "start": 15, "end": 35},
                                         queries, banks, bank_rows, shards, attempts)
        combined = next(row for row in phase if row["category"] == "ALL")
        self.assertEqual((combined["queries_new"], combined["queries_reused"]), (2, 1))
        self.assertEqual((combined["phase_elapsed_wall_s"], combined["worker_active_wall_s"],
                          combined["worker_process_wall_s"], combined["worker_process_wall_with_smoke_s"]),
                         (20, 14, 18, 36))
        self.assertEqual((combined["bank_builds_charged"], combined["bank_build_worker_s"]), (1, 15))
        self.assertEqual((combined["failed_attempts"], combined["unlaunched_attempts"]), (1, 1))
        self.assertIsNone(combined["actual_cpu_core_hours"])
        dino = next(row for row in backbone if row["category"] == "ALL" and row["backbone"] == "DINOv2-S-14")
        self.assertEqual((dino["query_encode_worker_s"], dino["query_encode_new_worker_s"]), (9., 6.))
        pc_selector = next(row for row in arm if row["category"] == "ALL" and row["arm"] == "PC_MAP_5")
        self.assertEqual((pc_selector["qwen_queries"], pc_selector["external_query_encodes"]), (3, 3))
        self.assertIsNone(pc_selector["isolated_map_and_readout_worker_s"])

    def test_jobs_preserve_order_after_smoke_reuse_and_balance_product_chunks(self):
        rows = [dict(category="part", id=str(i)) for i in range(10)]
        rows.insert(4, dict(category="other", id="x"))
        self.assertEqual(_expected_jobs(rows, {"1"}, 4), {
            "part-000": ["0", "2", "3"], "part-001": ["4", "5", "6"],
            "part-002": ["7", "8", "9"], "other-000": ["x"],
        })

    def test_unsupported_stage_is_rejected_before_access(self):
        for ds, phase in (("VisA", "dev"), ("KSDD2", "smoke"), ("new", "cal")):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                tables(ds, phase)


if __name__ == "__main__":
    unittest.main()
