"""Verify the offline export preserves the frozen training and validation schedules."""
import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import browser_curves as browser


class OfflineHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.read_data = False
        self.data = None
        self.external = []
        self.csp = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.read_data = tag == "script" and attributes.get("id") == "s0-data"
        self.external.extend(attributes[key] for key in ("href", "src") if key in attributes)
        if tag == "meta" and attributes.get("http-equiv") == "Content-Security-Policy":
            self.csp = attributes["content"]

    def handle_data(self, contents):
        if self.read_data:
            self.data = json.loads(contents)
            self.read_data = False


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class BrowserCurvesTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.metrics = self.root / "curves"
        self.metrics.mkdir()
        self.measured = self.metrics / "measured.csv"
        self.training = self.root / "training.csv"
        self.evidence = self.metrics / "evidence.json"
        self.output = self.root / "index.html"
        training, self.rows = [], []
        for i, head in enumerate(browser.HEADS):
            for epoch in browser.TRAIN_EPOCHS:
                train_loss = 1 / (epoch + i + 3)
                train = {"train_loss": train_loss, "learning_rate": .001,
                         "train_images_per_second": 100 + epoch, "train_seconds": 5}
                training.append(dict(head=head, epoch=epoch, **train))
                if epoch in browser.VALIDATION_EPOCHS:
                    measured = {metric: .5 for metric in browser.LOSS_METRICS + browser.RATE_METRICS}
                    measured["validation_bce"] = (1 + abs(epoch - browser.SELECTED_EPOCH)) / 100
                    for unit, n, positive in (("grid", 294912, 1778), ("max", 512, 256)):
                        counts = dict(n=n, positive=positive, tp=1, fp=3, tn=n - positive - 3,
                                      fn=positive - 1, equal=0, all_negative_accuracy=(n - positive) / n)
                        measured.update({f"{unit}_{key}": value for key, value in counts.items()})
                    self.rows.append(dict(head=head, epoch=epoch, train_bce=train_loss, weight=20,
                                          logits_sha256=str(i) * 64, **measured))
        write_csv(self.training, training)
        self.seal()

    def test_training_replay(self):
        payload = browser.build_payload(self.metrics, self.training)
        folder = self.root / "replay"
        folder.mkdir()
        samples = []
        for row in self.rows:
            for pop, n in (("train", 4096), ("normal_visible", 2732)):
                samples.append({**row, "population": pop, "train_logits_sha256": "a"*64,
                                "design_logits_sha256": row["logits_sha256"], "online_train_bce": row["train_bce"],
                                "grid_n": n*576, "grid_positive": 9757, "max_n": n, "max_positive": 1365,
                                "replay_bce": row["epoch"] / n})

        def seal():
            write_csv(folder/"metrics.csv", samples)
            data = dict(schema="train-replay-v1", table_sha256=sha256((folder/"metrics.csv").read_bytes()).hexdigest(),
                        validation_exact=96, count=96, epochs=browser.VALIDATION_EPOCHS, weight=20,
                        curves_sha256=payload["proof"]["evidence.json"], final=payload["proof"]["最终训练链"],
                        seed=42, zero_cut="logit > 0", training_split=dict(normal=1367, visible=1365, invisible=1364))
            proof = json.dumps(data).encode()
            (folder/"evidence.json").write_bytes(proof)
            return sha256(proof).hexdigest()

        pin = seal()
        updated = browser.include_replay(payload, folder, pin)
        self.assertNotIn("replay", payload)
        self.assertEqual(updated["replay"]["global"]["series"]["replay_bce"][1][31], 140/2732)
        self.assertEqual(updated["replay"]["local"]["series"]["replay_bce"][0][20], 30/4096)
        with self.assertRaisesRegex(ValueError, "training replay"):
            browser.include_replay(payload, folder, "0"*64)
        samples[-1]["max_n"] -= 1
        with self.assertRaisesRegex(ValueError, "checkpoint or split"):
            browser.include_replay(payload, folder, seal())
        samples.pop()
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            browser.include_replay(payload, folder, seal())

    def seal(self):
        write_csv(self.measured, self.rows)
        evidence = {
            "schema": browser.SCHEMA, "threshold": "logit > 0",
            "image_score": "maximum of all 576 logits", "provenance": "local-measurement",
            "epochs": list(browser.VALIDATION_EPOCHS), "rows": len(self.rows),
            "table": sha256(self.measured.read_bytes()).hexdigest(),
            "inputs": {"s0/training.csv": sha256(self.training.read_bytes()).hexdigest()},
            "final_sha256": "a" * 64, "dataset_revision": "b" * 40, "model_revision": "c" * 40,
        }
        self.evidence.write_text(json.dumps(evidence), encoding="utf-8")

    def test_offline_export_uses_exact_observations(self):
        payload = browser.build_payload(self.metrics, self.training)
        parser = OfflineHTML()
        parser.feed(browser.render(payload))
        result = parser.data
        self.assertEqual(parser.external, [])
        self.assertIn("default-src 'none'", parser.csp)
        self.assertEqual(result["heads"], ["pointwise", "local", "global"])
        self.assertEqual(result["trainEpochs"], list(range(1, 141)))
        self.assertEqual(result["validationEpochs"], [*range(1, 21), *range(30, 141, 10)])
        self.assertEqual(result["selectedEpoch"], 4)
        self.assertEqual([len(values) for values in result["train"]["train_loss"]], [140] * 3)
        self.assertEqual([len(values) for values in result["validation"]["grid_auroc"]], [32] * 3)
        self.assertEqual(result["train"]["train_loss"][2][20], 1 / 26)
        self.assertEqual(result["validation"]["validation_bce"][1][3], .01)
        self.assertEqual(result["validation"]["validation_bce"][1][20], .27)
        self.assertEqual(result["baselines"]["max"], .5)

    def test_embedded_json_escapes_html(self):
        parser = OfflineHTML()
        marker = "</script><img src='https://invalid.example'>"
        parser.feed(browser.render({"marker": marker}))
        self.assertEqual(parser.external, [])
        self.assertEqual(parser.data["marker"], marker)

    def test_modified_source_is_rejected(self):
        with self.training.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "frozen S0 curve evidence"):
            browser.build_payload(self.metrics, self.training)

    def test_resealed_duplicate_epoch_is_rejected(self):
        self.rows[0]["epoch"] = 2
        self.seal()
        with self.assertRaisesRegex(ValueError, "duplicate or malformed row"):
            browser.build_payload(self.metrics, self.training)

    def test_mismatched_selection_is_rejected(self):
        self.rows[0]["validation_bce"] = 0
        self.seal()
        with self.assertRaisesRegex(ValueError, "selected epoch"):
            browser.build_payload(self.metrics, self.training)

    def test_cli_refuses_to_overwrite_existing_output(self):
        command = [sys.executable, "-B", str(browser.TEMPLATE.with_suffix(".py")),
                   "--metrics", str(self.metrics), "--training", str(self.training),
                   "--out", str(self.output)]
        subprocess.run(command, check=True, capture_output=True)
        source = self.output.read_bytes()
        self.assertLess(len(source), 300_000)
        retry = subprocess.run(command, capture_output=True)
        self.assertNotEqual(retry.returncode, 0)
        self.assertEqual(self.output.read_bytes(), source)


if __name__ == "__main__":
    unittest.main()
