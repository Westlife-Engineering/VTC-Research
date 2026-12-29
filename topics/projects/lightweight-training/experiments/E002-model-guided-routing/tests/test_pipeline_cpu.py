"""The whole small-batch round on CPU with toy hosts: every runner runs end to end, resumes without duplicate
records, passes acceptance and summarises. The numbers are meaningless; the plumbing is the production code."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

RUN = Path(os.environ["E002_RUN"]) if os.environ.get("E002_RUN") else None


def lines(path: Path) -> int:
    return sum(1 for line in path.open() if line.strip()) if path.exists() else 0


@unittest.skipUnless(RUN, "needs E002_RUN with the frozen sample")
class Pipeline(unittest.TestCase):
    def test_small_batch_round(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from e002 import acceptance, extract, main_table, nested, overlays, summarize
        from e002.records import Store
        from tests.toy_hosts import install
        install()
        began = time.time()

        def call(module, *argv):
            with mock.patch.object(sys, "argv", [module.__name__, *argv]), contextlib.redirect_stdout(io.StringIO()):
                module.main()

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, E002_RUN=folder):
            run = Path(folder)
            shutil.copytree(RUN / "data", run / "data")
            for model in ("qwen", "ad"):
                call(extract, "--model", model, "--small")
                call(extract, "--model", model, "--support", "R2")
            for part in ("qwen", "ad", "qwen-ad"):
                call(main_table, "--part", part, "--small")
                for variant in ("r2", "shift"):
                    call(main_table, "--part", part, "--variant", variant)
            call(nested, "--model", "qwen", "--directions", "2", "6", "7")
            call(nested, "--model", "ad", "--directions", "2", "4", "6", "7")

            main = Store(run / "answers" / "main.jsonl")
            self.assertEqual(main.counts["qwen"], 24 + 8 + 16)  # base, R2 support, shifted menu
            self.assertEqual(main.counts["ad-self"], 24 + 8)
            self.assertEqual(main.counts["ad-compare"], 24 + 8 + 16)
            self.assertEqual(main.counts["q-attn"], 24)
            self.assertEqual(main.counts["div"], 24)
            self.assertEqual(len(main.keys), 24 * 18 + 8 * 5 + 16 * 4)
            rows = list(main.all())
            self.assertTrue(all(row["answer"]["decode_ok"] for row in rows))
            self.assertTrue(all(row["input"]["rows_query"] == 72 for row in rows if row["selection"].get("query_mode") == "cells"))
            self.assertEqual(sum(row["selection"]["support"] == "R2" for row in rows), 8 * 5)
            shifted = [row for row in rows if row["variant"] == "shift"]
            self.assertTrue(all(row["asked_id"].endswith("::reordered") for row in shifted))

            qwen, ad = (Store(run / "answers" / f"nested-{model}.jsonl") for model in ("qwen", "ad"))
            self.assertEqual(qwen.counts, dict(**{"d2-swap": 8, "d6-block": 8 * 17, "d7-gradxact": 8, "d7-swap": 8 * 6}))
            self.assertEqual(ad.counts, dict(**{"d2-swap": 8, "d4-replace": 8 * 20, "d6-block": 8 * 17, "d7-gradxact": 8}))
            swapped = [row for row in qwen.all() if row["arm"] == "d2-swap"]
            self.assertTrue(all(row["identity_exact"] for row in swapped))
            blocks = [row for row in qwen.all() if row["arm"] == "d6-block"]
            empty = [row for row in blocks if row["setting"] == "pred:none:L15-21"]
            self.assertEqual(len(empty), 8)
            self.assertTrue(all(row["delta"] == 0 and row["n_edges"] == 0 and not row["blocked_mass"] for row in empty))
            masked = [row for row in blocks if row["setting"].endswith("L15-21") and row["n_edges"] > 0]
            self.assertEqual(len(masked), 8 * 15)
            self.assertTrue(all(set(row["blocked_mass"]) == {str(k) for k in range(15, 22)} for row in masked))
            replaced = [row for row in ad.all() if row["arm"] == "d4-replace"]
            self.assertTrue(all(row["checks"]["decomposition_exact"] and row["checks"]["reaggregation_exact"] for row in replaced))
            endpoints = [row for row in replaced if row["n_cells"] == 576]
            self.assertEqual(len(endpoints), 16)
            self.assertTrue(all(row["endpoint"]["rows_exact"] for row in endpoints))
            by_endpoint = {(row["question_id"], row["direction"]): row["rows"]["changed"] for row in endpoints}
            for row in endpoints:
                query = row["question_id"]
                # A BF16 comparison row may coincide exactly at the paired and self endpoints.
                self.assertLessEqual(row["rows"]["changed"], 100)
                self.assertEqual(by_endpoint[query, "p2s"], by_endpoint[query, "s2p"])
            zero = [row for row in replaced if row["n_cells"] == 0]
            self.assertEqual(len(zero), 16)
            self.assertTrue(all(r["rows"]["changed"] == 0 and r["delta"] == 0 for r in zero))
            self.assertTrue(all(len(row["gradxact"]) == 576 for row in list(ad.all()) + rows if isinstance(row, dict) and "gradxact" in row))
            grad_ad = [row for row in ad.all() if row["arm"] == "d7-gradxact"]
            self.assertTrue(all(len(row["comparison_rows"]["gradxact"]) == 100 for row in grad_ad))

            # A second pass over everything finds nothing left to do and writes no record twice.
            before = {name: lines(run / "answers" / name) for name in ("main.jsonl", "nested-qwen.jsonl", "nested-ad.jsonl")}
            for part in ("qwen", "ad", "qwen-ad"):
                call(main_table, "--part", part, "--small")
                for variant in ("r2", "shift"):
                    call(main_table, "--part", part, "--variant", variant)
            call(nested, "--model", "qwen", "--directions", "2", "6", "7")
            call(nested, "--model", "ad", "--directions", "2", "4", "6", "7")
            self.assertEqual({name: lines(run / "answers" / name) for name in before}, before)

            report_q, report_a = acceptance.run("qwen"), acceptance.run("ad")
            decision = acceptance.run("rules")
            self.assertTrue(report_q["labels"]["passed"] and report_q["tower"]["raw_rows_match_stock"]
                            and report_q["tower"]["tower_replay_bitwise"] and all(report_q["tower"]["row_probe"].values())
                            and report_q["pooled"]["passed"] and report_q["nested"]["d6_empty_block"]["zero_delta"] == 8)
            self.assertTrue(report_a["tower"]["raw_rows_match_stock"] and report_a["tower"]["tower_replay_bitwise"]
                            and all(report_a["tower"]["comparison_rows"][key] for key in ("reference_self", "query_paired", "compare_positions_diagonal"))
                            and report_a["nested"]["d4"]["endpoints"] == 16 == report_a["nested"]["d4"]["endpoints_n"])
            self.assertTrue(decision["complete_small_batch"])
            self.assertIn(decision["primary"], ("strict", "first-token"))

            call(summarize)
            expected = {"main_table.csv", "same_question.csv", "choice_transitions.csv", "both_correct.csv", "selection_overlap.csv",
                        "selection_exchange.csv", "defect_reach.csv", "merger_distances.csv", "attention.csv", "truth_rank.csv",
                        "variants.csv", "cases.json", "timing_stages.csv", "timing_overview.json", "digest.txt",
                        "d2-swap_qwen.csv", "d2-swap_ad.csv", "d4-replace_ad.csv", "d6-block_qwen.csv", "d6-block_ad.csv",
                        "d7-gradxact_qwen.csv", "d7-gradxact_ad.csv", "d7-swap_qwen.csv"}
            self.assertTrue(expected <= {path.name for path in (run / "summary").iterdir()}, expected - {path.name for path in (run / "summary").iterdir()})
            overview = json.loads((run / "summary" / "timing_overview.json").read_text())
            self.assertEqual(overview["failed_or_interrupted"], [])
            cases = json.loads((run / "summary" / "cases.json").read_text())
            expected_count = sum(min(len(sides[key]), 2) for sides in cases.values() for key in ("rescued", "lost"))
            self.assertEqual(overlays.main(), expected_count)
            self.assertEqual(len(list((run / "summary" / "overlays").glob("*.png"))), expected_count)
            print(f"\npipeline round on CPU: {time.time() - began:.0f} s")


if __name__ == "__main__":
    unittest.main()
