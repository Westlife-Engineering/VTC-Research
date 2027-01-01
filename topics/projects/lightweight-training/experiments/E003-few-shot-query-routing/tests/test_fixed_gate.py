"""Synthetic fixed-gate tests. No experiment manifests or predictions are loaded."""
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import fixed_gate as gate
import formal_stats as stats
import quality
import publish_checks
from test_formal_stats import adaptive_predictions, make_row, prediction


_PAIRS = [("base", "other")]


def fixture():
    rows = [make_row(f"{prefix}{i}", state, f"product-{i // (n // 2)}")
            for prefix, state, n in (("v", "visible", 96), ("n", "normal", 48), ("i", "invisible", 48))
            for i in range(n)]
    panel = quality.Panel("dev1", 42, False, rows)
    visible_margins = {"base": dict(v0=6, v1=5, v2=6, v49=7), "other": dict(v0=11, v1=11, v2=10,
                                                                          v48=12, v49=15, v50=16, i0=11)}
    for name in visible_margins:
        offset = 5 if name == "other" else 0
        margins = dict.fromkeys((f"v{i}" for i in range(96)), 0) | visible_margins[name]
        margins.update({f"n{i}": value + offset for i, value in enumerate((10, 9, 8, 7, 5, 5))})
        panel.specs[name] = dict(k=16, mode="pool")
        panel.pred[name] = adaptive_predictions(name, rows, margins)
        panel.layout[name] = {r["group_id"]: dict(shot=1) for r in rows}
    panel.pred["other"]["v49-type"] = prediction("other", rows[49], "type", [1, 0, 2])
    gids = np.asarray([r["group_id"] for r in rows])
    normal = np.asarray([r["visibility"] == "normal" for r in rows])
    locks = {name: stats._observations(rows, records, 16, normal, gids, None)[1]
             for name, records in panel.pred.items()}
    return panel, locks


class FixedGateTest(TestCase):
    def test_strict_ties_and_fixed_three_question_transitions(self):
        panel, locks = fixture()
        self.assertEqual([locks[n]["value"] for n in ("base", "other")], [5, 10])
        self.assertEqual(locks["base"]["boundary_ties"], 2)
        line, = gate.analyze(panel, _PAIRS, locks)
        for suffix, value in dict(n=96, products=2, base_count=3, other_count=4, rescued=3, lost=2,
                                  retained=1, rescue_denominator=93, loss_denominator=3, net=1,
                                  ci_lo=0, ci_hi=1/48, delta=1/96).items():
            self.assertEqual(line[f"visible_joint_{suffix}"], value, suffix)
        self.assertEqual((line["normal_fpr_base_count"], line["normal_fpr_other_count"]), (4, 4))
        self.assertEqual((line["invisible_fpr_n"], line["invisible_fpr_other_rate"]), (48, 1/48))
        self.assertEqual(line["invisible_fpr_ci_hi"], 1/24)
        self.assertEqual((line["visible_recall_other_count"], line["visible_recall_ci_hi"]), (5, 2/48))

    def test_dev2_never_refits_thresholds_even_if_normal_distribution_shifts(self):
        panel, locks = fixture()
        panel.split, panel.thresholds = "dev2", deepcopy(locks)
        for row in panel.rows:
            if row["visibility"] == "normal":
                for name, margin in (("base", 20), ("other", 10)):
                    qid = row["questions"]["vis"]["question_id"]
                    panel.pred[name][qid] = prediction(name, row, "vis", [0, margin])
        with patch.object(stats, "_threshold", side_effect=AssertionError("unexpected calibration")):
            line, = gate.analyze(panel, _PAIRS, locks)
        self.assertEqual((line["base_threshold"], line["other_threshold"]), (5, 10))
        self.assertEqual((line["normal_fpr_base_count"], line["normal_fpr_other_count"]), (48, 0))
        self.assertEqual((line["normal_fpr_delta"], line["normal_fpr_ci_lo"], line["normal_fpr_ci_hi"]), (-1, -1, -1))
        panel.thresholds["other"]["value"] = 11
        with self.assertRaisesRegex(RuntimeError, "frozen threshold drift"):
            gate.analyze(panel, _PAIRS, locks)

    def test_rejects_input_drift_and_wrong_pair(self):
        panel, locks = fixture()
        for pairs in (_PAIRS * 2, [("base", "absent")], [("base", "base")]):
            with self.subTest(pairs=pairs), self.assertRaisesRegex(RuntimeError, "contrasts|distinct arms"):
                gate.analyze(panel, pairs, locks)
        with patch.dict(locks["base"], value=6), self.assertRaisesRegex(RuntimeError, "sealed dev1 threshold drift"):
            gate.analyze(panel, _PAIRS, locks)
        record = panel.pred["other"]["v1-vis"]
        for field, value in (("support_view_ids", ["changed"]), ("option_order", ["Yes", "No"])):
            with self.subTest(field=field), patch.dict(record, {field: value}), self.assertRaisesRegex(ValueError, "wrong|drift"):
                gate.analyze(panel, _PAIRS, locks)

    def test_reads_quality_format_writes_archive_and_checks_source_digests(self):
        panel, _ = fixture()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            panel.sources = [dict(path=str(root / "worker-0"), arms=["base", "other"])]
            quality.report(panel, root / "quality", pairs=_PAIRS)
            original = root / "quality" / "receipt.json"
            provenance = [dict(path=str(original), sha256=gate.e.digest(original))]
            with patch.object(gate.utilization, "collect_receipts", return_value=(panel, provenance)) as retrieve:
                gate.report(original, root / "gate")
                retrieve.assert_called_once_with([original], {"base", "other"}, "dev1")
                receipt = gate.e.read(root / "gate" / "receipt.json")
                self.assertEqual(receipt["threshold_source"], "sealed_dev1_reverified")
                self.assertEqual(receipt["pairs"], [["base", "other"]])
                self.assertEqual(receipt["parent_receipts"], provenance)
                table = root / "gate" / "gate-pairs.csv"
                self.assertEqual(receipt["outputs"], {table.name: gate.e.digest(table)})
                with table.open(newline="") as stream:
                    row, = csv.DictReader(stream)
                self.assertEqual(row["visible_joint_net"], "1")
                publish_checks.export(root / "gate", root / "publication", pairs=_PAIRS)
                self.assertEqual((root / "publication" / table.name).read_bytes(), table.read_bytes())
                self.assertEqual(gate.select_pairs(gate.e.read(original), [("other", "base")]), [("other", "base")])
                retrieve.reset_mock()
                original.with_name("thresholds.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    gate.report(original, root / "drift")
                retrieve.assert_not_called()

    def test_rejects_duplicate_receipt_sources_before_replay(self):
        receipt = dict(arms={"base": {}, "other": {}}, sources=[
            dict(path="/work/worker-0", arms=["base"]), dict(path="/work/worker-0", arms=["other"]),
        ])
        with self.assertRaisesRegex(RuntimeError, "duplicate or missing"):
            gate._check_source_inventory(receipt)

    def test_dev2_requires_complete_signed_direction_and_condition(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            gate.e.write(root / "index.json", {})
            lock = dict(index=str(root / "index.json"), tag="main",
                        sha256=gate.e.digest(root / "index.json"))
            arms = {n: dict(name=n, k=16) for n in ("base", "other", "third")}
            thresholds = {n: dict(value=i) for i, n in enumerate(arms)}
            gate.e.write(root / "main.json", dict(arms=list(arms.values()), thresholds=thresholds))
            pairs = [("base", "other"), ("base", "third")]
            design = dict(pairs=[list(p) for p in pairs], controls=[], coverage=[], groups={})
            item = dict(tag="main", support_seed=42, reorder=False, batch=3, design=design)
            receipt = dict(arms=arms, seed=42, reorder=False, batch=3)
            verify = gate._check_frozen_design
            with patch("confirmation.inspect", return_value=[item]):
                verify(lock, receipt, design, thresholds, pairs)
                for altered in (pairs[:1], pairs[::-1], [("other", "base"), pairs[1]],
                                pairs + [("other", "third")]):
                    with self.subTest(altered=altered), self.assertRaisesRegex(RuntimeError, "contrasts"):
                        verify(lock, receipt, design, thresholds, altered)
                with self.assertRaisesRegex(RuntimeError, "contrasts"):
                    verify(lock, receipt, dict(design, controls=design["pairs"]), thresholds, pairs)
                with self.assertRaisesRegex(RuntimeError, "arm or threshold"):
                    verify(lock, dict(receipt, arms=dict(arms, other=dict(k=64))), design, thresholds, pairs)
                with self.assertRaisesRegex(RuntimeError, "arm or threshold"):
                    verify(lock, receipt, design, dict(thresholds, base=dict(value=10)), pairs)
                with self.assertRaisesRegex(RuntimeError, "condition"):
                    verify(lock, dict(receipt, seed=2027), design, thresholds, pairs)

    def test_dev2_checks_confirmation_and_manifest_before_replaying(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            freeze = root / "main.json"
            fixture = dict(support_seed=42, reorder=False, batch=3, arms=[dict(name='test')])
            gate.e.write(freeze, fixture)
            freeze_hash = gate.e.digest(freeze)
            selection = root / "selection.json"
            gate.e.write(selection, {})
            index = root / "index.json"
            gate.e.write(index, dict(selection=gate.e.digest(selection), code=gate.dispatch.confirmation_code(),
                                     conditions={"main": {"sha256": freeze_hash}}))
            confirmation = dict(index=str(index), sha256=gate.e.digest(index), tag="main")
            spec = dict(confirmation=confirmation, jobs=[dict(fixture, module="study", action="evaluate", split="dev2",
                                                             freeze=str(freeze), freeze_hash=freeze_hash)])
            worker = root / "attempt-01" / "worker-0"
            sources = [dict(path=str(worker))]
            attempts = {worker.parent: (dict(spec=spec), None, None, None)}
            locks = {str(worker.parent): [dict(path=str(freeze), sha256=freeze_hash)]}
            receipt = dict(split="dev2", sources=sources)
            manifests = {"dev2.jsonl": "synthetic manifest digest"}
            with patch.object(gate.analysis_record, "check_sources", return_value=({}, attempts, locks)), \
                 patch.object(gate.analysis_record, "validate_panel_inputs", return_value=manifests) as check:
                self.assertEqual(gate._dev2_inputs(receipt),
                                 (manifests, {str(worker): locks[str(worker.parent)][0]}, confirmation))
                check.assert_called_once_with(gate.e, receipt, attempts)
                check.reset_mock()
                index.write_text("{}")
                with self.assertRaisesRegex(RuntimeError, "confirmation index changed"):
                    gate._dev2_inputs(receipt)
                check.assert_not_called()
