import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from adaptive import Block
from s0.records import canonical, sha_bytes, sha_file
from seedcheck import CACHE_DIGESTS, EPOCHS, HEADS
import seedcheck_summary as summary


def arm(head, *, late=False):
    directory = Path("/tmp") / head
    run = {
        "head": head, "train": {"sha256": CACHE_DIGESTS["train"]},
        "design": {"sha256": CACHE_DIGESTS["design"]}, "recipe": {}, "schedule_sha256": "schedule",
        "runtime": {}, "training_census": {}, "positive_weight": 20, "parent": None,
    }
    valid, train = [], []
    for epoch in range(1, EPOCHS + 1):
        train.append({"train_loss": 1 / epoch})
        loss = 0.7 if late and epoch == 20 else 0.8 if epoch in (4, 5) else 1.0 if epoch <= 10 else 1.1
        metrics = {
            "cell": {"auroc": 0.8, "average_precision": 0.7},
            "retention": {str(k): {"macro_defect_cell_recall": k / 576, "macro_hit_rate": 0.9,
                                  "visible_n": 250, "effective_categories": 24} for k in (72, 192)},
        }
        row = {
            "epoch": epoch, "step": 256 * epoch, "train_loss": train[-1]["train_loss"],
            "learning_rate": 0.00002,
            "validation": {"loss": loss, "metrics": metrics, "logits_sha256": f"logits-{epoch}"},
            "model": {"sha256": f"model-{epoch}"},
        }
        valid.append((directory, row))
    result = Block(directory, "run", run, train, valid, "state", "evidence", "summary")
    return summary.Arm(result, "GPU-fixture", "fixture-run", "exit", {}, "pip")


class SeedCheckSummaryTests(TestCase):
    def test_gate_reports_late_minimum_and_uses_actual_interval(self):
        baseline = {head: arm(head) for head in HEADS}
        self.assertTrue(summary.judgment(baseline)["stop"])
        self.assertTrue(all(row["epoch"] == 4 for row in summary.judgment(baseline)["heads"].values()))
        candidate = baseline | {"local": arm("local", late=True)}
        gate = summary.judgment(candidate)
        self.assertFalse(gate["stop"])
        self.assertEqual(gate["interval"], 10)
        self.assertEqual(gate["heads"]["local"]["epoch"], 20)
        self.assertEqual(gate["heads"]["local"]["reason"], "monitor")
        self.assertIsNone(summary.judgment({"local": candidate["local"]}))
        row, curve = summary.rows_for_arm(44, "local", candidate["local"], baseline["local"], gate)
        self.assertEqual(row["selected_epoch"], 20)
        self.assertFalse(row["epoch20_stop"])
        self.assertEqual(row["selected_epoch_delta_vs_seed42"], 16)
        self.assertEqual(row["selected_recall_72"], 0.125)
        self.assertEqual(row["selected_recall_192"], 192 / 576)
        self.assertEqual(row["selected_visible_n_72"], 250)
        self.assertEqual([item["epoch"] for item in curve], list(range(1, 21)))
        self.assertEqual([item["epoch"] for item in curve if item["selected"]], [20])

    def test_success_receipt_rejects_changed_launcher_artifact(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / ("20261220T000000Z-gpu41-" + "a" * 32)
            folder.mkdir()
            for name in summary.reg.LAUNCH_FILES:
                (folder / name).write_text("{}\n")
            snapshot = {"pip.freeze": sha_file(folder / "pip.freeze")}
            (folder / "snapshot.json").write_bytes(canonical(snapshot))
            digest = sha_bytes(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode())
            request = {"run_id": folder.name, "source": digest}
            (folder / "request.json").write_bytes(canonical(request))
            status = {
                "run_id": folder.name, "rc": 0, "conflict": False,
                "files": {path.name: [path.stat().st_size, sha_file(path)] for path in folder.iterdir()},
            }
            exit_path = folder / "exit.json"
            exit_path.write_bytes(canonical(status))
            expected = sha_file(exit_path)
            self.assertEqual(summary.verify_launcher(folder, request, expected), (status, snapshot, expected))
            (folder / "output.log").write_text("changed")
            with self.assertRaisesRegex(ValueError, "launcher digest mismatch"):
                summary.verify_launcher(folder, request, expected)
