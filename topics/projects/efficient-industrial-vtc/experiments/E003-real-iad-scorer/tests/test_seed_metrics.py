"""Verify raw-logit lineage, metric reproduction and the selected-epoch markers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest

import numpy as np

from seed_metrics import Arm, EPOCHS, HEADS, SEEDS, figure, measure_arm, plt, verify_design_order
from s0.records import canonical, sha_bytes


class SeedMetrics(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.logits = np.array([[-2., -1.], [0., -1.], [0., 3.], [2., -1.]], dtype="<f4")
        self.target = np.array([[False, False], [False, False], [True, False], [True, False]])
        self.visible = self.target.any(axis=1)
        self.payload = self.logits.tobytes()
        sha = sha_bytes(self.payload)
        self.file = self.directory / f"logits-epoch-01-{sha}.f32le"
        self.file.write_bytes(self.payload)
        loss = sum((20 if y else 1) * math.log1p(math.exp((-1 if y else 1) * float(x)))
                   for x, y in zip(self.logits.flat, self.target.flat, strict=True)) / self.target.size
        self.ranking = {"auroc": 9.5/12, "average_precision": .5, "positive_cells": 2, "negative_cells": 6}
        self.validation = {"logits_file": self.file.name, "logits_sha256": sha, "loss": loss,
                           "metrics": {"cell": self.ranking}}
        summary = {"epochs": [{"epoch": 1, "step": 256, "train_loss": .75, "model": {"sha256": "a"*64},
                               "validation": self.validation}]}
        self.arm = Arm(self.directory, {"positive_weight": 20}, summary)
        self.exported = {"run_id": "sample-run", "step": "256", "logits_sha256": sha,
                         "checkpoint_sha256": "a"*64, "design_bce": str(loss), "train_bce": ".75",
                         "cell_ap": ".5", "cell_auroc": str(9.5/12), "selected": "True"}

    def measure(self, seed=43, main=None):
        differences = dict(cell_ap=0., cell_auroc=0., bce=0., seed42_main=0.)
        rows = measure_arm(self.arm, {(seed, "pointwise", 1): self.exported}, seed, "pointwise", "sample-run",
                           self.target, self.visible, main, differences)
        return rows[0]

    def test_measures_cells_and_image_maximum(self):
        row = self.measure()
        self.assertTrue(row["selected"])
        self.assertEqual(row["grid_ap"], .5)
        self.assertAlmostEqual(row["grid_auroc"], 9.5/12)
        self.assertEqual((row["grid_tp"], row["grid_fp"], row["grid_tn"], row["grid_fn"]), (1, 1, 5, 1))
        self.assertEqual(row["grid_equal"], 2)
        self.assertEqual(row["grid_accuracy"], .75)
        self.assertAlmostEqual(row["grid_balanced_accuracy"], 2/3)
        self.assertEqual((row["max_auroc"], row["max_ap"], row["max_accuracy"], row["max_equal"]), (1., 1., 1., 1))

    def test_rejects_modified_raw_logits(self):
        self.file.write_bytes(bytes([1]) + self.payload[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.measure()

    def test_rejects_exported_identity_or_ranking_mismatch(self):
        for name, invalid, error in (("checkpoint_sha256", "b"*64, "summary disagree"),
                                     ("cell_ap", ".6", "seed table ap")):
            with self.subTest(name=name):
                old = self.exported[name]
                self.exported[name] = invalid
                with self.assertRaisesRegex(ValueError, error):
                    self.measure()
                self.exported[name] = old

    def test_rejects_seed42_main_table_with_different_logits(self):
        with self.assertRaisesRegex(ValueError, "main table raw evidence differs"):
            self.measure(seed=42, main={("pointwise", 1): {"logits_sha256": "c"*64}})

    def test_checks_order_contents_and_digest(self):
        payload = canonical(["one", "two"])
        (self.directory / "design-order.json").write_bytes(payload)
        verify_design_order(self.directory, ("one", "two"), sha_bytes(payload))
        with self.assertRaisesRegex(ValueError, "different design view order"):
            verify_design_order(self.directory, ("two", "one"), sha_bytes(payload))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_design_order(self.directory, ("one", "two"), "d"*64)

    def test_figure_preserves_each_seed_and_selected_epoch(self):
        first = self.measure()
        rows = [dict(first, seed=seed, head=head, epoch=epoch, selected=epoch == seed-40)
                for seed in SEEDS for head in HEADS for epoch in EPOCHS]
        for unit, count in (("grid", 12), ("max", 9)):
            with self.subTest(unit=unit):
                fig = figure(rows, unit)
                self.addCleanup(plt.close, fig)
                self.assertEqual(len(fig.axes), count)
                for ax in fig.axes:
                    self.assertEqual([line.get_xdata()[0] for line in ax.lines if line.get_marker() == "D"],
                                     [2, 3, 4])
                    self.assertEqual(ax.yaxis.get_major_formatter().decimals, 1)
