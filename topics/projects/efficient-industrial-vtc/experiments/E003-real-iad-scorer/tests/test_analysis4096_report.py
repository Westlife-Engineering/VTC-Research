"""Exercise a complete synthetic primary run, continuation and publication."""
from pathlib import Path
import csv
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import blocks
from analysis4096.__main__ import publish
from analysis4096.report import analyse
from analysis4096.sources import Cohort, load_chain, load_design
from s0.fit4096 import SCHEMA, Split
from s0.geometry import MODEL_REVISION, WIDTH
from s0.head import mask_loss
from s0.manifest import DATASET_REVISION
from s0.metrics4096 import baselines, evaluate
from s0.recipe4096 import Recipe4096
from s0.records import canonical, code_fingerprint, read_json, sha_bytes, sha_file


DESIGN = "a" * 64
TRAIN = "b" * 64
WEIGHT = 20.
MEMORY = {"peak_allocated_bytes": 100, "peak_reserved_bytes": 120}


def write(path, value):
    data = canonical(value)
    path.write_bytes(data)
    return sha_bytes(data)


def cohort_fixture():
    n = 8
    ids = tuple(f"private/view-{i}.jpg" for i in range(n))
    objects = tuple(f"private/object-{i}" for i in range(n))
    categories = ("a", "a", "a", "a", "b", "b", "b", "b")
    visibility = ("normal", "normal", "visible", "visible") * 2
    coverage = torch.zeros(n, 576)
    coverage[[2, 3, 6, 7], 300] = .03
    coverage[[2, 3, 6, 7], 500] = .09
    rows = torch.linspace(1., 0., 576, dtype=torch.bfloat16)[None, :, None].expand(n, 576, WIDTH)
    provenance = dict(sha256=DESIGN, host_sha256="c" * 64, source_sha256="d" * 64, split_sha256="e" * 64)
    split = Split(ids, categories, visibility, rows, coverage, provenance)
    return Cohort(split, objects, np.array([False, False, True, False, False, False, False, False]))


def make_block(path, head, end, cohort, references, predecessor, code):
    path.mkdir(parents=True)
    first = 0 if end == 20 else end - 10
    epochs = list(range(first + 1, end + 1))
    evaluations = epochs if not first else [end]
    recipe = Recipe4096().resolved()
    schedule = write(path / "schedule.json", ["test fixture schedule", end])
    split = cohort.split
    run = {
        "schema": SCHEMA, "mode": "extension" if first else "train", "head": head, "recipe": recipe,
        "runtime": {"device_type": "cpu"}, "code_sha256": code, "adjustment_reason": None,
        "start_step": 256 * first, "final_step": 256 * end, "positive_weight": WEIGHT,
        "train": split.provenance | {"sha256": TRAIN}, "design": split.provenance, "parent": None,
        "schedule_sha256": schedule, "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
        "grid": [24, 24], "parameters": 8, "linear_macs_per_view": 100,
        "training_census": {"views": 4096, "positive_cells": 4096, "negative_cells": 4096 * 575},
    }
    if predecessor is not None:
        run["parent"] = {k: predecessor[k] for k in ("directory", "run_sha256", "summary_sha256", "state_sha256")}
    run_sha = write(path / "run.json", run)
    write(path / "design-order.json", list(split.ids))
    baseline_sha = write(path / "baselines.json", {
        "run_sha256": run_sha, "design_sha256": DESIGN, "metrics": references, "seconds": .1,
    })
    events = [{"event": "invocation", "cache_load_seconds": {"train": 2., "design": 1.}, "cwd": "/private/path"}]
    rows = []
    validations = []
    for epoch in epochs:
        row = {
            "epoch": epoch, "step": epoch * 256, "train_loss": 1 - epoch * .002 if end == 20 else .95,
            "train_seconds": .5, "train_memory": MEMORY, "train_images_per_second": 8192., "learning_rate": 1e-5,
        }
        rows.append(row)
        if epoch in evaluations:
            logits = torch.linspace(.5, 0, 576).repeat(len(split.ids), 1)
            if epoch >= {"pointwise": 8, "local": 12, "global": 2}[head]:
                logits[[2, 3, 6, 7], 300] = 1
            if head == "pointwise" and epoch == 30:
                logits[[2, 3, 6, 7], 500] = 1
            metrics = evaluate(logits, split.rows, split.coverage, split.categories, split.visibility)
            raw = logits.numpy().astype("<f4", copy=False).tobytes()
            sha = sha_bytes(raw)
            name = f"logits-epoch-{epoch:02d}-{sha}.f32le"
            (path / name).write_bytes(raw)
            row = row | {
                "validation": {
                    "logits_file": name, "logits_sha256": sha, "metrics": metrics,
                    "loss": float(mask_loss(logits, split.coverage, WEIGHT)), "inference_seconds": .2,
                    "metrics_seconds": .1, "inference_images_per_second": 40., **MEMORY,
                },
                "model": {"sha256": "f" * 64, "file": f"private-epoch-{epoch}.pt"},
            }
            validations.append(row)
        events.append({"event": "epoch", "epoch_summary": row})
    best = max(validations, key=lambda row: (row["validation"]["metrics"]["selection_score"], -row["epoch"]))
    candidate = {
        "directory": str(path), "run_sha256": run_sha, "epoch": best["epoch"], "model": best["model"],
        "selection_score": best["validation"]["metrics"]["selection_score"],
    }
    if predecessor is None:
        selection = {"best": best["epoch"], "reference": 8}
        primary = incumbent = candidate
        replay = {8, best["epoch"], end}
    else:
        primary, incumbent = predecessor["primary_best"], predecessor["extended_best"]
        if candidate["selection_score"] > incumbent["selection_score"]:
            incumbent = candidate
        selection = {"primary_best": primary, "extended_best": incumbent}
        replay = {end}
    replayed = {}
    for row in validations:
        if row["epoch"] in replay:
            epoch = row["epoch"]
            digest = row["validation"]["logits_sha256"]
            replayed[str(epoch)] = digest
            events.append({"event": "validation_replay", "epoch": epoch, "logits_sha256": digest,
                           "model": row["model"], "inference_seconds": .2, "metrics_seconds": .1})
    state = "6" * 64
    write(path / "latest.json", {"step": 256 * end, "state_sha256": state})
    summary = {
        "outcome": "passed", "run_sha256": run_sha, "state_sha256": state, "schedule_sha256": schedule,
        "updates": len(epochs) * 256, "start_step": 256 * first, "final_step": 256 * end, "epochs": validations,
        "train_epochs": rows, "baselines_sha256": baseline_sha, "train_seconds": .5 * len(epochs),
        "train_images_per_second": 8192., "images_processed": 4096 * len(epochs), "train_memory": MEMORY,
        "log": "events.jsonl", "last_loss": rows[-1]["train_loss"], "first_loss": rows[0]["train_loss"],
        "max_preclip_gradient_norm": 3., "last": end, "replayed_epochs": replayed, **selection,
    }
    summary_sha = write(path / "summary.json", summary)
    events.append({"event": "completed", "step": summary["final_step"], "summary_sha256": summary_sha})
    (path / "events.jsonl").write_bytes(b"".join(map(canonical, events)))
    parent = {
        "directory": str(path), "run_sha256": run_sha, "summary_sha256": summary_sha,
        "state_sha256": state, "primary_best": primary, "extended_best": incumbent,
    }
    return (path, run, summary, summary_sha), parent


def make_formal(runs, cohort):
    code = code_fingerprint()
    (runs / "data").mkdir()
    lock_sha = write(runs / "data" / "lock.json", {"files": {"catalog-design.jsonl": "8" * 64}})
    formal = runs / "formal"
    formal.mkdir()
    protocol = {
        "train": TRAIN, "design": DESIGN, "code_sha256": code, "minimum_drop": blocks.MIN_DROP,
        "heads": list(blocks.HEADS), "controller_sha256": sha_file(Path(blocks.__file__)),
    }
    write(formal / "protocol.json", protocol)
    split = cohort.split
    references = baselines(split.rows, split.coverage, split.categories, split.visibility)
    parents = {}
    for end in (20, 30):
        observed = {}
        for head in blocks.HEADS:
            observed[head], parents[head] = make_block(
                formal / f"epoch-{end:03d}" / head, head, end, cohort, references, parents.get(head), code,
            )
        decision = blocks.decision(end, observed, code)
        write(formal / f"decision-{end:03d}.json", decision)
    final_sha = write(formal / "final.json", decision)
    return lock_sha, final_sha


@unittest.skipUnless(os.environ.get("S0_REPORT_TEST_TMP") or os.environ.get("S0_RUNS"),
                     "set the S0 run root for synthetic publication scratch")
class ReportTests(unittest.TestCase):
    def setUp(self):
        specified = os.environ.get("S0_REPORT_TEST_TMP")
        self.scratch = Path(specified) if specified else Path(os.environ["S0_RUNS"]) / "tmp-reports"
        self.scratch.mkdir(parents=True, exist_ok=True)

    def test_design_lock_joins_full_size_metadata_without_originals(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temp:
            runs = Path(temp)
            data = runs / "data"
            data.mkdir()
            n = 512
            categories = [f"class_{i // 2 % 24}" for i in range(n)]
            visibility = ["normal", "visible"] * 256
            ids = [f"private/{i}.jpg" for i in range(n)]
            objects = [f"private/{i}" for i in range(n)]
            cover = torch.zeros(n, 576)
            cover[1::2, 7] = 0.1
            cache = {
                "ids": ids, "categories": categories, "visibility": visibility, "objects": objects, "groups": ids,
                "rows": torch.zeros(1, dtype=torch.bfloat16).expand(n, 576, WIDTH), "coverage": cover,
                **cohort_fixture().split.provenance,
            }
            rows = [dict(view_id=view, role="design", category=cat, visibility=state, object_id=obj, group_id=obj,
                         mask_pixels=None if state == "normal" else 2_500)
                    for view, cat, state, obj in zip(ids, categories, visibility, objects, strict=True)]
            catalog = data / "catalog-design.jsonl"
            catalog.write_bytes(b"".join(map(canonical, reversed(rows))))
            lock = write(data / "lock.json", {
                "schema": "realiad-s0-data-v1", "dataset_revision": DATASET_REVISION,
                "training_categories": sorted(set(categories)), "held_out": ["not-in-s0"],
                "files": {"sources.json": cache["source_sha256"], "splits.json": cache["split_sha256"],
                          "catalog-design.jsonl": sha_file(catalog)},
            })
            with patch("analysis4096.sources.load_split", return_value=cache) as load:
                loaded = load_design(runs, lock, DESIGN)
                load.assert_called_once_with(runs / "cache", "design", DESIGN)
                self.assertEqual(loaded.split.ids, tuple(ids))
                self.assertEqual(int(loaded.tiny.sum()), 256)
                catalog.write_bytes(catalog.read_bytes() + b"x")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_design(runs, lock, DESIGN)

    def test_certified_chain_tamper_detection_and_shareable_publication(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temp:
            runs = Path(temp)
            cohort = cohort_fixture()
            lock, final = make_formal(runs, cohort)
            with patch("analysis4096.sources.load_design", return_value=cohort):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_chain(runs, "0" * 64, lock)
                design, chain, provenance = load_chain(runs, final, lock)
            tables, verified = analyse(design, chain)
            self.assertEqual(len(tables["training"]), 90)
            self.assertEqual(len(tables["validation"]), 64)
            self.assertEqual(
                {row["epoch"] for row in tables["validation"] if row["method"] == "pointwise"},
                {*range(1, 21), 30},
            )
            self.assertEqual(verified["checkpoint_epochs"]["pointwise"]["primary_best"], 8)
            self.assertEqual(verified["checkpoint_epochs"]["pointwise"]["cumulative_best"], 30)
            self.assertEqual(verified["checkpoint_epochs"]["global"]["cumulative_best"], 2)
            self.assertTrue(tables["decisions"][0]["extend"])
            self.assertFalse(tables["decisions"][1]["extend"])
            self.assertTrue(any(row["recall_delta"] < 0 for row in tables["paired_macro_visible"]))
            output = runs / "shareable"
            publish(output, tables, provenance | verified)
            self.assertEqual(len(list(output.glob("*.pdf"))), 4)
            data = read_json(output / "evidence.json")
            self.assertTrue(data["outputs_sha256"])
            for name, digest in data["outputs_sha256"].items():
                self.assertEqual(sha_file(output / name), digest)
            for path in [*output.glob("*.csv"), output / "evidence.json"]:
                payload = path.read_bytes()
                self.assertLess(len(payload), 1_000_000)
                self.assertNotIn(b"/private", payload)
                self.assertNotIn(b"private/", payload)
                self.assertNotIn(b".pt", payload)
            with (output / "paired_category_tiny_visible.csv").open() as stream:
                rows = list(csv.DictReader(stream))
                self.assertTrue(any(row["category"] == "b" and row["visible_n"] == "0" for row in rows))
            end = chain[-1][1]["pointwise"]
            record = end.summary["epochs"][0]["validation"]
            record["metrics"]["cell"]["auroc"] -= .01
            with self.assertRaisesRegex(ValueError, "recomputed metric disagrees"):
                analyse(design, chain)
            record["metrics"]["cell"]["auroc"] += .01
            logits_path = end.directory / record["logits_file"]
            logits_path.write_bytes(logits_path.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                analyse(design, chain)


if __name__ == "__main__":
    unittest.main()
