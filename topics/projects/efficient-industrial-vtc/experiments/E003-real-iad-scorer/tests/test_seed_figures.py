import csv
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from adaptive import Block
import seed_figures as figures
import seedcheck_summary as summary


RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reference_arms():
    replication = RESULTS / "replication"
    curves = RESULTS / "curves"
    repeat_data = json.loads((replication / "evidence.json").read_bytes())
    curve_data = json.loads((curves / "evidence.json").read_bytes())
    assert figures.digest((replication / "epochs.csv").read_bytes()) == repeat_data["epochs_sha256"]
    assert figures.digest((curves / "measured.csv").read_bytes()) == curve_data["table"]
    assert repeat_data["repeat_sha256"] == figures.REFERENCE
    measured = {(row["head"], row["epoch"]): row for row in rows(curves / "measured.csv")}
    arms = {}
    for head in figures.HEADS:
        points = []
        for row in rows(replication / "epochs.csv"):
            if row["head"] != head:
                continue
            obs = measured[(head, row["epoch"])]
            assert all(row[f"{field}_equal"] == "True" for field in (
                "train", "val", "metrics", "logits", "checkpoint"))
            assert (obs["train_bce"], obs["validation_bce"]) == (row["repeat_train"], row["repeat_val"])
            assert obs["logits_sha256"] == row["repeat_logits_sha256"]
            retention = {
                str(k): {"macro_defect_cell_recall": float(obs[f"recall_{k}"]),
                         "macro_hit_rate": float(obs[f"hit_{k}"]),
                         "visible_n": 256, "effective_categories": 24}
                for k in figures.BUDGETS
            }
            points.append({
                "epoch": int(row["epoch"]), "step": int(row["step"]),
                "learning_rate": float(row["learning_rate"]), "train_loss": float(row["repeat_train"]),
                "model": {"sha256": row["repeat_model_sha256"]},
                "validation": {"loss": float(row["repeat_val"]), "logits_sha256": row["repeat_logits_sha256"],
                               "metrics": {"retention": retention, "cell": {
                                   "average_precision": float(obs["grid_ap"]),
                                   "auroc": float(obs["grid_auroc"]),
                               }}},
            })
        run = {"head": head, "train": {"sha256": figures.CACHE["train"]},
               "design": {"sha256": figures.CACHE["design"]}, "recipe": {},
               "schedule_sha256": "fixture", "runtime": {}, "training_census": {},
               "positive_weight": 20, "parent": None}
        block = Block(replication, "", run, [{"train_loss": row["train_loss"]} for row in points],
                      [(replication, row) for row in points], "", "", "")
        fit = repeat_data["heads"][head]["fit"]
        arms[head] = summary.Arm(block, "GPU-fixture-seed42", fit["run_id"], fit["exit_sha256"], {}, "")
    return arms


def synthetic_arm(arm, seed):
    validations = []
    for directory, row in arm.block.validations:
        # Exercise a tied early minimum for 43 and a minimum at epoch 20 for 44.
        epoch = row["epoch"]
        valid = row["validation"]
        loss = (.12 if epoch in (3, 4) else .01 + valid["loss"]) if seed == 43 else (
            .12 if epoch == 20 else .025 + valid["loss"])
        metrics = valid["metrics"]
        retention = {
            k: value | {"macro_defect_cell_recall": min(
                value["macro_hit_rate"], value["macro_defect_cell_recall"] + (seed-42)*.001)}
            for k, value in metrics["retention"].items()
        }
        validations.append((directory, row | {"validation": valid | {
            "loss": loss, "metrics": metrics | {"retention": retention},
        }}))
    return replace(arm, block=replace(arm.block, validations=validations),
                   run_id=f"synthetic-{seed}-{arm.block.run['head']}", gpu=f"GPU-fixture-seed{seed}")


def write_export(root, *, candidates=False, edit=None):
    """Use the production row exporter with lightweight reference and synthetic input."""
    root.mkdir()
    baseline = reference_arms()
    groups = {42: baseline}
    if candidates:
        groups.update({number: {head: synthetic_arm(arm, number) for head, arm in baseline.items()}
                       for number in (43, 44)})
    evidence = {
        "schema": summary.seed.SCHEMA, "scope": "local-measurement: frozen train and design",
        "epoch": summary.seed.EPOCHS, "reference_final_sha256": summary.REFERENCE_SHA256,
        "cache": {k: {"sha256": v} for k, v in summary.seed.CACHE_DIGESTS.items()},
        "complete": candidates, "arms": {}, "gates": dict.fromkeys(map(str, figures.SEEDS)),
    }
    heads, epochs = [], []
    for number, group in groups.items():
        gate = summary.judgment(group)
        evidence["gates"][str(number)] = gate
        for head, arm in group.items():
            source, points = summary.rows_for_arm(number, head, arm, baseline[head], gate)
            heads.append(source)
            epochs.extend(points)
            evidence["arms"][f"{number}/{head}"] = {"gpu_uuid": arm.gpu, "run_id": arm.run_id}
    if edit is not None:
        edit(heads, epochs)
    for name, records in (("epochs", epochs), ("heads", heads)):
        file = root / f"{name}.csv"
        summary.reg.csv_write(file, records[0].keys(), records)
        evidence[f"{name}_sha256"] = figures.digest(file.read_bytes())
    payload = json.dumps(evidence).encode("utf-8")
    (root / "evidence.json").write_bytes(payload)
    return figures.digest(payload)


class SeedFigureTests(TestCase):
    def test_partial_export_preserves_missing_arms(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            expected = write_export(source)
            curves, provenance = figures.load_data(source, expected)
        self.assertEqual(set(curves), {(42, head) for head in figures.HEADS})
        self.assertTrue(all(arm["low"] == 4 and len(arm["epochs"]) == 20 for arm in curves.values()))
        self.assertEqual(len(provenance["missing_arms"]), 6)

    def test_complete_export_uses_earliest_minimum_and_epoch20(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            write_export(source, candidates=True)
            curves, provenance = figures.load_data(source)
        self.assertEqual([curves[(seed, "local")]["low"] for seed in figures.SEEDS], [4, 3, 20])
        self.assertEqual(provenance["missing_arms"], [])

    def test_hash_checks(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            write_export(source)
            with self.assertRaisesRegex(ValueError, "evidence.json: SHA-256 mismatch"):
                figures.load_data(source, "0"*64)
            with (source / "epochs.csv").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "epochs.csv: SHA-256 mismatch"):
                figures.load_data(source)

    def test_corrupt_scope_and_metrics_are_rejected_even_with_new_hashes(self):
        cases = {
            "incomplete epoch range": lambda heads, epochs: epochs.pop(),
            "duplicate epoch": lambda heads, epochs: epochs.append(epochs[0]),
            "inconsistent validation minimum": lambda heads, epochs: heads[0].update(selected_epoch=7),
            "endpoint differs": lambda heads, epochs: heads[0].update(epoch20_design_bce=.32),
            "invalid design_bce": lambda heads, epochs: epochs[0].update(design_bce="NaN"),
            "invalid recall_72": lambda heads, epochs: epochs[0].update(recall_72=1.04),
            "unexpected retention denominator": lambda heads, epochs: epochs[0].update(categories_72=23),
        }
        for message, edit in cases.items():
            with self.subTest(message=message), TemporaryDirectory() as directory:
                source = Path(directory) / "source"
                write_export(source, edit=edit)
                with self.assertRaisesRegex(ValueError, message):
                    figures.load_data(source)

    @skipUnless(os.environ.get("IVT_FONTS"), "locked plot fonts are needed for rendering")
    def test_pngs_are_deterministic_and_carry_source_hashes(self):
        from PIL import Image

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            expected = write_export(source, candidates=True)
            for name in ("first", "second"):
                figures.render(source, root / name, Path(os.environ["IVT_FONTS"]), expected)
            provenance = json.loads((root / "first/figure-sources.json").read_bytes())
            for name in ("loss.png", "recall.png"):
                self.assertEqual((root / "first" / name).read_bytes(), (root / "second" / name).read_bytes())
                with Image.open(root / "first" / name) as figure:
                    self.assertGreater(figure.width, 1800)
                    self.assertEqual(json.loads(figure.info["Description"]), provenance["inputs"])
