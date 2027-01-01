"""Synthetic tests for score-only direction assignment and fixed AB scoring."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import direction_source as ds
import publish_checks
import quality
from test_direction_probe import _digest, _fixture


def _panels():
    probe, probe_maps = _fixture(ds._STAGES)
    for row in probe.rows:
        row["refs"].extend(((None, "C-reference"), (None, "D-reference")))
    route = quality.Panel("dev1", 42, False, probe.rows)
    model = dict(seed=42, weights=dict(step=384))
    maps = {}
    t1 = ds.probe._arm("t1", "zero")
    for source, name in ds._ROUTE_ARMS.items():
        route.specs[name] = dict(name=name, k=16, mode="wide", which=source, model=model)
        route.layout[name], route.pred[name] = {}, {}
        for row in route.rows:
            gid = row["group_id"]
            index = int(gid.rsplit("-", 1)[1])
            original = probe.layout[t1][gid]
            item = dict(original, router_support_ids=[row["refs"][ord(letter) - 65][1] for letter in source])
            if source == "AB":
                score = probe_maps[t1, gid].copy()
            else:
                score = np.ones(256, dtype=np.float32)
                max_cell = 255 if source == "ABCD" else 8 if source == "B" and index < 48 else 0
                score[max_cell] = 3
                item["idx"] = sorted(np.argsort(-score, kind="stable")[:16])
            maps[name, gid] = score
            route.layout[name][gid] = item
    return probe, probe_maps, route, maps


def _directions(probe, probe_maps, route, maps):
    return ds._score_directions(route, maps, probe, probe_maps, dict.fromkeys(
        (row["group_id"] for row in probe.rows), 0))


def _fake_probe_receipt(root):
    scores = root / "scores" / "synthetic-probe"
    scores.mkdir(parents=True)
    attempt = root / "runs" / "synthetic-probe" / "attempt-01"
    outputs = {}
    for name in ("direction-probe.csv", "direction-margins.csv"):
        file = scores / name
        file.write_text("synthetic csv\n")
        outputs[name] = ds.e.digest(file)
    doc = dict(
        command=["CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "direction_probe"],
        split="dev1", support_seed=42, training_seed=42, reorder=False, batch=3, stages=ds._STAGES,
        n_visible=96, n_workpieces=192, draws=2000, outputs=outputs,
        definitions=dict(fixed_controls={rule: i for i, rule in enumerate(ds.probe._FLIPS)}),
        sources=[dict(path=str(attempt / "worker-0"))], attempts={str(attempt): {}},
    )
    receipt = scores / "receipt.json"
    receipt.write_text(json.dumps(doc))
    return receipt, attempt


class DirectionSourceTest(unittest.TestCase):
    def test_peaks_and_xor_assignment_require_no_truth_or_predictions(self):
        probe, probe_maps, route, maps = _panels()
        ds._validate_route_panel(route, probe)
        route.pred.clear()
        probe.pred.clear()
        for row in route.rows:
            for key in ("questions", "loc", "visibility"):
                del row[key]
        directions = _directions(probe, probe_maps, route, maps)
        self.assertEqual(directions["visible-0"], dict(A=0, B=1, AB=0, ABCD=3))
        self.assertEqual(directions["visible-50"], dict(A=0, B=0, AB=0, ABCD=3))
        self.assertEqual(ds._assignment(dict(A=1, B=2, AB=3, ABCD=0)),
                         dict(A="centered_ud", B="centered_lr", AB="centered", ABCD="centered_opposite"))

    def test_rejects_wrong_bank_or_original_ab_evidence(self):
        probe, probe_maps, route, maps = _panels()
        gid = "visible-0"
        b = ds._ROUTE_ARMS["B"]
        ab = ds._ROUTE_ARMS["AB"]
        route.layout[b][gid]["router_support_ids"] = route.rows[0]["support_view_ids"]
        with self.assertRaisesRegex(RuntimeError, "unexpected support identity"):
            _directions(probe, probe_maps, route, maps)
        route.layout[b][gid]["router_support_ids"] = ["B-reference"]
        maps[ab, gid][0] = 11
        with self.assertRaisesRegex(RuntimeError, "reference AB layout, adapter or FP32 scores differ"):
            _directions(probe, probe_maps, route, maps)

    def test_raster_ties_and_invalid_index_rank(self):
        probe, probe_maps, route, maps = _panels()
        name, gid = ds._ROUTE_ARMS["B"], "visible-0"
        maps[name, gid][0] = maps[name, gid][8]
        self.assertEqual(_directions(probe, probe_maps, route, maps)[gid]["B"], 0)
        route.layout[name][gid]["idx"] = list(range(1, 17))
        with self.assertRaisesRegex(RuntimeError, "ranking differs"):
            _directions(probe, probe_maps, route, maps)

    def test_fixed_gate_and_paired_change_scopes(self):
        probe, probe_maps, route, maps = _panels()
        table, assignments = ds.analyze(probe, _directions(probe, probe_maps, route, maps))
        self.assertEqual(assignments["B"], dict(centered_lr=48, centered=48))
        self.assertEqual(len(table), 96)
        index = {(r["stage"], r["base_source"], r["other_source"], r["scope"], r["metric"]): r for r in table}
        for stage in ds._STAGES:
            direction = index[stage, "B", "AB", "direction_changed", "direction_correct"]
            self.assertEqual((direction["n"], direction["n_changed"], direction["before"], direction["after"],
                              direction["before_rate"], direction["after_rate"], direction["rescued"], direction["lost"]),
                             (48, 48, 12, 12, 0.25, 0.25, 12, 12))
            loc = index[stage, "B", "AB", "all_visible", "loc"]
            joint = index[stage, "B", "AB", "all_visible", "joint"]
            self.assertEqual((loc["rescued"], loc["lost"], loc["net"]), (2, 1, 1))
            self.assertEqual((joint["rescued"], joint["lost"], joint["net"]), (2, 0, 2))
            self.assertIsNotNone(joint["ci_lo"])
            empty = index[stage, "A", "AB", "direction_changed", "loc_without_none"]
            self.assertEqual((empty["n"], empty["net"], empty["ci_lo"]), (0, 0, None))

    def test_probe_receipt_rejects_alternate_condition_and_tampering(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, attempt = _fake_probe_receipt(root)
            with patch.object(ds.e, "ROOT", root):
                doc, parents, seal = ds._probe_receipt(receipt)
                self.assertEqual(parents, [attempt])
                self.assertEqual(seal["sha256"], ds.e.digest(receipt))
                alternate = dict(doc, support_seed=2027)
                receipt.write_text(json.dumps(alternate))
                with self.assertRaisesRegex(RuntimeError, "primary three-stage"):
                    ds._probe_receipt(receipt)
                receipt.write_text(json.dumps(doc))
                (receipt.parent / "direction-margins.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    ds._probe_receipt(receipt)

    def test_probe_rejects_unmatched_registered_evidence(self):
        probe, _, _, _ = _panels()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, _ = _fake_probe_receipt(root)
            with patch.object(ds.e, "ROOT", root), \
                    patch.object(ds.joint_factors, "_collect", return_value=(probe, {})), \
                    patch.object(ds.direction_signal, "gpu_maps") as raw:
                with self.assertRaisesRegex(RuntimeError, "registered probe evidence differs"):
                    ds._collect_probe(receipt)
                raw.assert_not_called()

    def test_publisher_preserves_probe_and_router_source_groups(self):
        probe, probe_maps, route, maps = _panels()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            receipt, probe_attempt = _fake_probe_receipt(root)
            route_attempt = root / "runs" / "synthetic-route" / "attempt-01"
            probe.sources = [dict(path=str(probe_attempt / "worker-0"), arms=sorted(probe.specs))]
            route.sources = [dict(path=str(route_attempt / worker), arms=arms) for worker, arms in
                             zip(("worker-0", "worker-1"), (list(route.specs)[:2], list(route.specs)[2:]), strict=True)]
            provenance = dict(manifests={"dev1.jsonl": "sha"}, decoder="B3", training_seed=42)
            peaks = dict.fromkeys((row["group_id"] for row in probe.rows), 0)
            sealed = dict(path=str(receipt), sha256=ds.e.digest(receipt))
            with patch.object(ds.e, "ROOT", root), \
                    patch.object(ds, "_collect_probe", return_value=(probe, provenance, probe_maps, peaks, sealed)), \
                    patch.object(ds.joint_factors, "_collect", return_value=(route, deepcopy(provenance))), \
                    patch.object(ds.direction_signal, "gpu_maps", return_value=maps):
                ds.report(root / "out", receipt, route_attempt, [])
            publish_checks.export(root / "out", root / "published", pairs=[("k16.wide_a", "k16.wide_b")])
            doc = json.loads((root / "published" / "source.json").read_text())
            self.assertEqual(set(doc["outputs"]), {"direction-source.csv"})
            self.assertEqual(doc["parents"], [[str(probe_attempt)], [str(route_attempt)]])
            self.assertIn("offline fixed Wide AB", doc["settings"]["definitions"]["scope"])

    def test_low_quota_stops_before_access(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            sentinel = root / ".ops-20270101" / "LOW"
            sentinel.parent.mkdir()
            sentinel.touch()
            with patch.object(ds.e, "ROOT", root), patch.object(ds, "_collect_probe") as collect:
                with self.assertRaisesRegex(RuntimeError, "direction probe paused"):
                    ds.report(root / "out", root / "unopened", root / "unopened-attempt", [])
                collect.assert_not_called()
