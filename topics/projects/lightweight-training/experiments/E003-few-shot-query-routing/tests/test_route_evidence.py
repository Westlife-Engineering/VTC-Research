from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import bridge_results as bridge
import quality
import route_evidence as evidence
import test_diagnostics as fixtures


class RouteEvidenceTests(unittest.TestCase):
    def setUp(self):
        source = fixtures.DiagnosticsTests()
        source.setUp()
        self.addCleanup(source.doCleanups)
        self.mask = source.path
        self.root = self.mask.parent
        self.panel = quality.Panel("dev1", 42, False, source.rows)
        self.left, self.right = "k16.wide_ab", "k16.r2_ab"
        self.pairs = [(self.left, self.right)]
        for row in self.panel.rows:
            row["camera"] = "C2" if row["group_id"] == "large" else "C1"
            row["code"] = row["questions"]["type"]["semantic_answer"]
            row["refs"] = [("one", "ref-a", "a"), ("two", "ref-b", "b")]
        filler = list(range(35, 46)) + list(range(50, 53))
        options = ((self.left, "Wide < A", "wide", "a"), (self.right, "R2", "r2", "b"))
        for arm, source_arm, mode, hash_prefix in options:
            self.panel.specs[arm] = dict(name=arm, k=16, mode=mode, which="AB", model={"checkpoint": "same"})
            hits = self.panel.pred[arm] = {}
            for qid, rec in source.preds[source_arm].items():
                hits[qid] = dict(rec, route=arm, kq=16)
            self.panel.layout[arm] = {
                gid: dict(idx=sorted(cells + filler), layout_id=f"{i}-{arm}", score_sha=hash_prefix * 64,
                          router_support_ids=["ref-a", "ref-b"])
                for i, (gid, cells) in enumerate(source.selections[source_arm].items())
            }

    def test_quality_only_stratifies_swaps_and_locates_counterexamples(self):
        report, figures = evidence.summarize(self.panel, self.mask)
        self.assertIsNone(report["bridge"])
        self.assertEqual(len(report["contrasts"]), 1)
        self.assertIn(("k64.wide_ab", "k64.r2_ab"), report["missing_default_contrasts"])
        result = report["contrasts"][0]
        tiny = result["strata"]["visible_tiny"]
        other = result["strata"]["visible_other"]
        normal = result["strata"]["normal"]
        self.assertEqual(tiny["entered_positive"], 1)
        self.assertEqual(tiny["pixel_coverage_delta"], 3)
        self.assertEqual(tiny["coverage_transitions"], {"01": 1})
        self.assertEqual(tiny["answer_events"]["exchanged"]["loc"]["rescued"], 1)
        self.assertEqual(tiny["by_defect_type"]["SCR"]["loc_rescued"], 1)
        self.assertEqual(other["by_camera"]["C2"]["both_covered_loc_wrong"], 1)
        self.assertEqual(other["answer_events"]["exchanged"]["loc"]["both_covered_still_wrong"], 1)
        self.assertEqual(normal["answer_events"]["exchanged"]["alarm"]["added"], 1)
        self.assertEqual(result["strata"]["invisible"]["mean_jaccard"], 1.0)
        cases = result["examples"]
        changed = cases["coverage_gain_still_wrong"]["example"]
        self.assertEqual(changed["group_id"], "large")
        self.assertEqual(changed["question_id"], "large-loc")
        self.assertEqual(changed["sources"][self.right]["layout_id"], f"1-{self.right}")
        self.assertEqual(changed["entered_positive"], [255])
        self.assertEqual(cases["first_coverage_localization_rescued"]["example"]["covered_pixels"], [0, 3])
        self.assertEqual(len(figures), 3)
        for content in figures.values():
            tree = ElementTree.fromstring(content)
            self.assertFalse(tree.findall(".//{http://www.w3.org/2000/svg}image"))
        json.dumps(report, allow_nan=False)

    def test_existing_bridge_authorizes_only_matched_and_verified_nearest_evidence(self):
        attempts = self.root / "attempt"
        material = attempts / "worker-0"
        material.mkdir(parents=True)
        (attempts / "config.json").write_text("{}")
        (material / "arms.json").write_text(json.dumps([{"name": n} for n in self.panel.specs]))
        self.panel.sources = [dict(path=str(material), config=bridge.digest(attempts / "config.json"),
                                   files={"arms.json": bridge.digest(material / "arms.json")},
                                   arms=list(self.panel.specs))]
        bridge_path = self.root / "bridge-attempt"
        replay = bridge_path / "worker-0"
        replay.mkdir(parents=True)
        model_file = replay / "head.pt"
        model_file.write_bytes(b"fixture")
        head = dict(mode="r2", path=str(model_file), sha256=bridge.digest(model_file), weights="c"*64)
        worker = dict(path=replay, job={"split": "dev1", "r3": head}, host={}, config={
            key: "pin" for key in ("e001", "model", "data", "model_lock")
        })
        actual = dict(worker, path=material)
        samples, records = {}, []
        for source in self.panel.rows:
            gid = source["group_id"]
            refs = ["ref-a", "ref-b"]
            samples[gid] = dict(source, router_ids=refs)
            budgets = {}
            for k in (16, 64):
                wide = self.panel.layout[self.left][gid]["idx"] if k == 16 else list(range(k))
                r2 = self.panel.layout[self.right][gid]["idx"] if k == 16 else list(range(k))
                intersection = len(set(wide).intersection(r2))
                budgets[str(k)] = dict(
                    idx=dict(wide=wide, r2=r2, r3=r2, equal=wide), intersection=intersection,
                    wide_boundary=sum(map(bridge.on_boundary, wide)), r2_boundary=sum(map(bridge.on_boundary, r2)),
                    r3_vs_equal_exchanged=k-intersection, jaccard=intersection/(2*k-intersection),
                    first_nearest_change=0.125, r2_larger_center=0.1, r2_relation=0.2,
                )
            records.append(dict(
                group_id=gid, view_id=source["view_id"], router_support_ids=refs,
                wide="a"*64, r2="b"*64, r3="c"*64, opportunities=2048, nearest_changes=100,
                empty_pairs=[4, 4], r2_best_ref_switch=4,
                center_wide=0.2, center_rel=0.3, relation=0.1,
                r3_mean_abs_weight_change=0.01, r3_max_abs_weight_change=0.05, r3_mean_score_change=0.01,
                budgets=budgets,
            ))

        def write():
            with gzip.open(replay / "neighbors.jsonl.gz", "wt") as stream:
                for rec in records:
                    stream.write(json.dumps(rec) + "\n")

        write()
        with (
            patch.object(bridge, "workers", side_effect=lambda path, module: [worker if module == "extensions" else actual]),
            patch.object(bridge, "locked_manifests"),
            patch.object(bridge, "dev_panel", return_value=samples),
        ):
            report, _ = evidence.summarize(self.panel, self.mask, bridge_attempt=bridge_path)
            pair = report["contrasts"][0]
            self.assertEqual(pair["bridge_scope"], "wide_r2")
            self.assertEqual(report["bridge"]["quality_matches"][self.left]["selected_rasters"], 4)
            self.assertEqual(pair["strata"]["visible_tiny"]["bridge"]["r2_selected_nearest_changes"], 16)
            self.assertEqual(pair["strata"]["visible_tiny"]["bridge"]["r2_selected_nearest_opportunities"], 128)
            records[0]["r2"] = "d"*64
            write()
            with self.assertRaisesRegex(ValueError, "quality score digest differs"):
                evidence.summarize(self.panel, self.mask, bridge_attempt=bridge_path)

    def test_unsafe_split_and_unmatched_model_rejected_before_reading_masks(self):
        with patch.object(evidence.diagnostics, "summarize") as read:
            invalid = deepcopy(self.panel)
            invalid.split = "dev2"
            with self.assertRaisesRegex(ValueError, "only dev1"):
                evidence.summarize(invalid, self.mask)
            invalid.split = "dev1"
            invalid.specs[self.right]["model"] = {"checkpoint": "other"}
            with self.assertRaisesRegex(ValueError, "share K, Adapter"):
                evidence.summarize(invalid, self.mask)
            read.assert_not_called()

    def test_quota_stop_on_marker_or_low_remaining(self):
        ops = self.root / "watch"
        ops.mkdir()
        latest = ops / "latest.json"
        latest.write_text('{"remaining": 15, "session": {"remaining": 1.0}}')
        evidence.quota_checkpoint(ops)
        latest.write_text('{"remaining": 1, "session": {"remaining": 15}}')
        with self.assertRaisesRegex(SystemExit, "below 1%"):
            evidence.quota_checkpoint(ops)
        latest.write_text('{"remaining": 15}')
        evidence.quota_checkpoint(ops)
        (ops / "LOW").touch()
        with self.assertRaisesRegex(SystemExit, "LOW"):
            evidence.quota_checkpoint(ops)
