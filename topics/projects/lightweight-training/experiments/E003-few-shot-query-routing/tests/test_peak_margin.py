"""Synthetic tests for the dev1-only P5 confidence audit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import peak_margin as pm
import publish_checks
import quality
from test_formal_stats import adaptive_predictions, make_row, prediction


def score_map(upper_left=True):
    scores = np.full(256, 4, dtype=np.float32)
    indices = np.flatnonzero(pm._CELL_QUADRANT == (0 if upper_left else 3))[:15]
    scores[indices] = 7
    scores[indices[0]] = 8
    scores[8] = 6
    return scores


def fixture():
    rows = []
    for state, size in pm._STRATA.items():
        for i in range(size):
            row = make_row(f"{state}-{i}", state, category=f"product-{i % 3}")
            loc = row["questions"]["loc"]
            loc["option_ids"].update(D="upper-right", E="lower-left")
            loc["letters"].extend(("D", "E"))
            rows.append(row)
    panel = quality.Panel("dev1", 2027, True, rows)
    maps = {}
    for route, (constant, peak) in pm._PAIRS.items():
        for arm, mode in ((constant, "constant"), (peak, "peak")):
            panel.specs[arm] = dict(name=arm, k=16, mode=route, which="AB",
                                    model=dict(head="p5", input_mode=mode, seed=43, weights=dict(step=96)))
            panel.layout[arm] = {}
            panel.pred[arm] = adaptive_predictions(arm, rows, correct={f"visible-{0 if mode == 'peak' else 1}"})
            for row in rows:
                gid = row["group_id"]
                i = int(gid.rsplit("-", 1)[1])
                scores = score_map(upper_left=i % 4 == 0) if i % 2 == 0 else np.ones(256, dtype=np.float32)
                idx = sorted(np.argsort(-scores, kind="stable")[:16].tolist())
                cue = 0 if i % 4 != 2 or mode == "constant" else 3
                panel.layout[arm][gid] = dict(
                    idx=idx, score_sha="same-score", router_support_ids=["A", "B"], llm_support_ids=["A"],
                    raw="raw", adapted="adapted", hint_direction=cue,
                )
                maps[arm, gid] = scores
                loc = panel.pred[arm][f"{gid}-loc"]
                panel.pred[arm][f"{gid}-loc"] = prediction(arm, row, "loc", [*loc["logits"], 0, 0])
                if (mode, row["visibility"], i) in {("peak", "normal", 2), ("constant", "invisible", 1)}:
                    panel.pred[arm][f"{gid}-vis"] = prediction(arm, row, "vis", [0, 1])
    return panel, maps


class PeakMarginTest(unittest.TestCase):
    def test_score_spans_raster_ties_and_clipping(self):
        scores = score_map()
        selected = sorted(np.argsort(-scores, kind="stable")[:16])
        self.assertEqual(pm.confidence(scores, selected), (0, 0.5))
        scores[8] = 0
        selected = np.flatnonzero(pm._CELL_QUADRANT == 0)[:16]
        scores[selected[-1]] = 7
        scores[np.flatnonzero(pm._CELL_QUADRANT == 0)[16]] = 6
        self.assertEqual(pm.confidence(scores, selected), (0, 1.0))
        scores[8] = 8
        tied = sorted(np.argsort(-scores, kind="stable")[:16])
        self.assertEqual(pm.confidence(scores, tied), (0, 0.0))
        scores[:] = 5
        self.assertEqual(pm.confidence(scores, list(range(16))), (0, 0.0))
        with self.assertRaisesRegex(RuntimeError, "ranking differs"):
            pm.confidence(scores, list(range(1, 17)))
        with self.assertRaisesRegex(RuntimeError, "FP32"):
            pm.confidence(scores.astype(float), list(range(16)))

    def test_auc_ties_and_whole_product_draws(self):
        margins = np.array([0.8, 0.2, 0.8, 0.1])
        positives = np.array([True, True, False, False])
        products = np.array(["a", "b", "unused"])
        product = np.array([0, 1, 0, 1])
        weights = np.array([[2, 1, 0], [0, 0, 3]])
        all_, within, a, b, unused = list(pm.auc_rows(margins, positives, ~positives, product, products, weights))
        self.assertEqual((all_["n_pairs"], all_["auc"]), (4, 0.625))
        self.assertEqual((within["n_pairs"], within["auc"]), (2, 0.75))
        self.assertEqual((a["n_positive"], a["n_negative"], a["n_pairs"], a["auc"]), (1, 1, 1, 0.5))
        self.assertEqual(b["auc"], 1.0)
        self.assertEqual((unused["n_positive"], unused["n_negative"], unused["auc"]), (0, 0, None))
        self.assertEqual((all_["valid_draws"], all_["invalid_draws"], all_["ci_lo"]), (1, 1, 5 / 9))
        self.assertEqual((within["valid_draws"], within["invalid_draws"], within["ci_hi"]), (1, 1, 2 / 3))

    def test_valid_pooled_draw_with_no_within_product_pairs(self):
        margins = np.array([1.0, 0.0])
        positive = np.array([True, False])
        products = np.array(["a", "b"])
        product = np.array([0, 1])
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        all_, within, *_ = pm.auc_rows(margins, positive, ~positive, product, products, weights)
        self.assertEqual((all_["auc"], all_["ci_lo"], all_["valid_draws"], all_["invalid_draws"]), (1, 1, 1, 2))
        self.assertEqual((within["auc"], within["ci_lo"], within["valid_draws"], within["invalid_draws"]),
                         (None, None, 0, 3))
        empty, *_ = pm.auc_rows(margins, positive, np.zeros(2, dtype=bool), product, products, weights)
        self.assertEqual((empty["n_pairs"], empty["auc"], empty["ci_lo"], empty["invalid_draws"]), (0, None, None, 3))

    def test_roles_remain_separate_and_fixed_boundary_includes_ties(self):
        panel, maps = fixture()
        margins, strata = pm.analyze(panel, maps)
        outcomes = {r["comparison"]: r for r in margins if r["scope"] == "all_products" and r["route"] == "wide"}
        for task, n_pos, n_neg in (
            ("correct_vs_incorrect_visible_direction", 72, 24),
            ("visible_vs_normal", 96, 48),
            ("visible_vs_invisible", 96, 48),
        ):
            self.assertEqual((outcomes[task]["n_positive"], outcomes[task]["n_negative"]), (n_pos, n_neg))
        index = {(r["visibility"], r["stratum"], r["metric"]): r for r in strata if r["route"] == "wide"}
        group = index["visible", "all", "visible_joint"]
        self.assertEqual((group["n"], group["n_high"], group["rescued"], group["lost"], group["net"]),
                         (96, 48, 1, 1, 0))
        self.assertEqual(group["high_rate"], 0.5)
        high = index["visible", "high", "visible_joint"]
        self.assertEqual((high["n"], high["direction_correct"], high["direction_accuracy"]), (48, 24, 0.5))
        low = index["visible", "low", "visible_joint"]
        self.assertEqual((low["n"], low["direction_accuracy"], low["rescued"], low["lost"]), (48, 1.0, 0, 1))
        self.assertEqual(index["normal", "high", "alarm"]["net"], 1)
        self.assertEqual(index["normal", "low", "alarm"]["net"], 0)
        self.assertEqual(index["invisible", "high", "alarm"]["net"], 0)
        self.assertEqual(index["invisible", "low", "alarm"]["net"], -1)
        self.assertIsNone(index["invisible", "low", "alarm"]["direction_accuracy"])
        self.assertEqual((group["model_seed"], group["support_seed"], group["reorder"]), (43, 2027, True))

    def test_pair_rejects_constant_score_or_cue_drift(self):
        panel, maps = fixture()
        base, other = pm._PAIRS["wide"]
        gid = "visible-0"
        maps[base, gid] = maps[base, gid].copy()
        maps[base, gid][-1] = 11
        with self.assertRaisesRegex(RuntimeError, "raw scores differ"):
            pm._paired_confidence(panel, maps, base, other)
        maps[base, gid] = maps[other, gid]
        panel.layout[other][gid]["hint_direction"] = 3
        with self.assertRaisesRegex(RuntimeError, "locked rule"):
            pm._paired_confidence(panel, maps, base, other)

    def test_rejects_outside_role_before_loading_raw_artifacts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "runs" / "synthetic" / "attempt-01"
            attempt.mkdir(parents=True)
            config = dict(spec=dict(jobs=[dict(module="study", action="evaluate",
                                               split="dev2", support_seed=42, reorder=False)]))
            (attempt / "config.json").write_text(json.dumps(config))
            with patch.object(pm.e, "ROOT", root), patch.object(pm.quality, "collect") as collect, \
                    patch.object(pm.analysis_record, "check_sources") as seals, \
                    patch.object(pm.direction_signal, "gpu_maps") as raw:
                with self.assertRaisesRegex(RuntimeError, "outside the dev1 evaluation condition"):
                    pm.report(root / "out", [attempt], [])
                self.assertFalse((root / "out").exists())
                collect.assert_not_called()
                seals.assert_not_called()
                raw.assert_not_called()

    def test_low_stops_before_collection(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ops = root / ".ops-20270101"
            ops.mkdir()
            (ops / "LOW").touch()
            with patch.object(pm.e, "ROOT", root), patch.object(pm.joint_factors, "_collect") as collect:
                with self.assertRaisesRegex(RuntimeError, "analysis paused"):
                    pm.report(root / "out", [root / "unopened"], [])
                collect.assert_not_called()

    def test_receipt_publishes_both_aggregate_tables(self):
        panel, maps = fixture()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / "runs" / "synthetic" / "attempt-01"
            panel.sources = [dict(path=str(attempt / "worker-0"), arms=sorted(pm._NAMES))]
            with patch.object(pm.e, "ROOT", root), \
                    patch.object(pm.joint_factors, "_collect", return_value=(panel, dict(training_seed=43))), \
                    patch.object(pm.direction_signal, "gpu_maps", return_value=maps):
                pm.report(root / "out", [attempt], [])
            publish_checks.export(root / "out", root / "published", pairs=[pm._PAIRS["r2"]])
            receipt = json.loads((root / "published" / "source.json").read_text())
            self.assertEqual(set(receipt["outputs"]), {"peak-margin.csv", "peak-strata.csv"})
            self.assertEqual(receipt["parents"], [[str(attempt)]])
            self.assertIn("0.5", receipt["settings"]["definitions"]["strata"])
            for file in receipt["outputs"]:
                published = (root / "published" / file).read_text()
                self.assertIn(pm._PAIRS["r2"][0], published)
                self.assertNotIn(pm._PAIRS["wide"][0], published)
