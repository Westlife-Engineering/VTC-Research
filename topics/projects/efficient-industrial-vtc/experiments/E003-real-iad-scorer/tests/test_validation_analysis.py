"""Check validation-selected reporting against a frozen synthetic run."""
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from analysis4096.__main__ import publish
from analysis4096.report import analyse
from analysis4096.sources import load_chain
from blocks import HEADS
from s0.records import read_json, sha_file
from test_analysis4096_report import cohort_fixture, make_formal, write


SCHEMA = "real-iad-s0-validation-v2"


@unittest.skipUnless(os.environ.get("S0_REPORT_TEST_TMP") or os.environ.get("S0_RUNS"),
                     "set the S0 run root for synthetic publication scratch")
class ValidationAnalysisTests(unittest.TestCase):
    def setUp(self):
        specified = os.environ.get("S0_REPORT_TEST_TMP")
        scratch = Path(specified) if specified else Path(os.environ["S0_RUNS"]) / "tmp-reports"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name)
        self.cohort = cohort_fixture()
        self.lock, _ = make_formal(self.runs, self.cohort)
        self.formal = self.runs / "formal"
        legacy_path = self.formal / "decision-020.json"
        self.legacy = read_json(legacy_path)
        self.assertTrue(self.legacy["extend"])
        # The fixture has a valid historical request for another block at epoch 20.
        self.final = {
            "schema": SCHEMA, "epoch": 20, "extend": False, "next_epoch": None,
            "legacy_sha256": sha_file(legacy_path), "heads": {},
            "first_retrospective_stop": 20, "policy": {"validation": "weighted-bce"},
            "replay": {"job": "synthetic", "exit_sha256": "f" * 64},
        }
        for head in HEADS:
            entry = self.legacy["heads"][head]
            directory = Path(entry["directory"])
            summary = read_json(directory / "summary.json", entry["summary_sha256"])
            # Scores remain fixed after each head's first recall optimum, making the minimum tied.
            epoch = {"pointwise": 8, "local": 12, "global": 2}[head]
            selected = summary["epochs"][epoch - 1]
            self.final["heads"][head] = {"validation_best": {
                "epoch": epoch, "loss": selected["validation"]["loss"], "model_sha256": selected["model"]["sha256"],
                "logits_sha256": selected["validation"]["logits_sha256"], "summary_sha256": entry["summary_sha256"],
                "directory": str(directory),
            }}
        self.gate = ModuleType("valgate")
        self.gate.__file__ = __file__
        self.gate.SCHEMA = SCHEMA
        self.gate.verify_final = Mock()
        for guard in (patch.dict(sys.modules, {"valgate": self.gate}),
                      patch("analysis4096.sources.load_design", return_value=self.cohort)):
            guard.start()
            self.addCleanup(guard.stop)

    def load(self):
        digest = write(self.formal / "final.json", self.final)
        return load_chain(self.runs, digest, self.lock)

    def test_validation_terminal_receipt_and_publication(self):
        design, chain, evidence = self.load()
        self.gate.verify_final.assert_called_once_with(self.formal, self.final, self.legacy)
        self.assertEqual([record["epoch"] for record, _ in chain], [20])
        self.assertTrue(evidence["validation_final"]["legacy_extend"])
        terminal = evidence["validation_final"]
        self.assertEqual(terminal["replay"], self.final["replay"])
        tables, verified = analyse(design, chain, validation_final=terminal)
        self.assertTrue(tables["decisions"][-1]["extend"])
        self.assertEqual(verified["checkpoint_epochs"]["pointwise"]["validation_best"], 8)
        self.assertEqual(verified["checkpoint_epochs"]["local"]["validation_best"], 12)
        self.assertEqual(verified["checkpoint_epochs"]["global"]["validation_best"], 2)
        output = self.runs / "publication"
        publish(output, tables, evidence | verified)
        self.assertTrue((output / "loss_curves.pdf").is_file())
        self.assertTrue((output / "validation_best_paired.pdf").is_file())
        with (output / "selections.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertTrue(any(row["role"] == "validation_best" and row["selection_basis"] == "minimum_design_bce"
                            for row in rows))
        self.assertTrue(any(row["role"] == "cumulative_best" and row["selection_basis"] == "historical_max_recall"
                            for row in rows))
        with (output / "paired_macro_visible.csv").open() as source:
            comparisons = {row["comparison"] for row in csv.DictReader(source)}
        self.assertTrue({"validation_best", "validation_best_vs_cumulative_best",
                         "validation_best_vs_common_last"}.issubset(comparisons))
        self.assertNotIn(str(self.runs), (output / "evidence.json").read_text())
        terminal["heads"]["local"]["epoch"] += 1
        with self.assertRaisesRegex(ValueError, "validation BCE selection disagrees"):
            analyse(design, chain, validation_final=terminal)

    def test_invalid_terminal_evidence_refuses_analysis(self):
        digest = self.final["legacy_sha256"]
        self.final["legacy_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "archived training decision"):
            self.load()
        self.gate.verify_final.assert_not_called()
        self.final["legacy_sha256"] = digest
        self.gate.verify_final.side_effect = ValueError("invalid checkpoint replay receipt")
        with self.assertRaisesRegex(ValueError, "invalid checkpoint replay receipt"):
            self.load()
