import json
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import envelope as env
import r3_train
import r4_audit as audit
import routing_extra as rx


def raster_top(values, k):
    return set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:k])


class R4AuditTests(unittest.TestCase):
    def test_projection_achieves_minimum_exchanges_by_exhaustive_mixtures(self):
        fixtures = (
            ((0., 1., 2., 0.), (1., 1., 3., 2.)),
            ((1., 1., 0., 2.), (1., 1., 2., 0.)),
        )
        for reference_a, reference_b in fixtures:
            distances = torch.tensor((reference_a, reference_b))
            choices = list(product(*[(a, (a + b) / 2, b) for a, b in zip(reference_a, reference_b, strict=True)]))
            for k in (1, 2, 3):
                attainable = [raster_top(values, k) for values in choices]
                for wanted in combinations(range(len(reference_a)), k):
                    desired = set(wanted)
                    free = torch.tensor([2. if i in desired else -1. for i in range(len(reference_a))])
                    projected = rx.closest_feasible(distances, free, k).tolist()
                    actual = raster_top(projected, k)
                    self.assertIn(tuple(projected), choices)
                    self.assertEqual(len(desired - actual), min(len(desired - s) for s in attainable))

    def test_projection_keeps_raster_ties_even_when_they_force_a_swap(self):
        distances = torch.tensor([[1., 1., 0.], [1., 1., .5]])
        free = torch.tensor([0., 2., 0.])
        mask = torch.tensor([False, True, False])
        result = audit.evaluate(distances, distances.mean(0), free, mask, 1)
        self.assertEqual(result["idx"][audit.FREE], [1])
        self.assertEqual(result["idx"][audit.PROJECTED], [0])
        self.assertEqual(result["minimum_replacements"], 1)
        self.assertEqual(result["positive"][audit.FREE], 1)
        self.assertEqual(result["positive"][audit.PROJECTED], 0)

    def test_coverage_pairs_and_tiny_stratum(self):
        def record(mask_pixels, positive_cells):
            idx = dict.fromkeys(audit.METHODS, [0, 1])
            idx[audit.FREE] = [0, 2]
            row = dict(
                idx=idx, positive={tag: len(set(ids).intersection(positive_cells)) for tag, ids in idx.items()},
                minimum_replacements=1, free_scores_above_max=1, free_scores_below_min=0,
            )
            return dict(
                tiny=audit._tiny({"mask_pixels": mask_pixels}), positive_cells=positive_cells,
                modes={mode: {str(k): row for k in env.BUDGETS} for mode in env.MODES},
            )

        records = [record(2621, [2]), record(2622, [1]), record(4000, [0, 2])]
        summary, comparisons = audit.aggregate("fixture", records)
        pair = next(r for r in comparisons if r["method"] == audit.FREE and r["baseline"] == audit.PROJECTED)
        self.assertEqual((pair["rescued_workpieces"], pair["lost_workpieces"]), (1, 1))
        self.assertEqual((pair["replaced_slots"], pair["changed_workpieces"]), (3, 3))
        self.assertEqual((pair["selected_positive_gains"], pair["selected_positive_losses"]), (2, 1))
        self.assertEqual((pair["net_positive_hits"], pair["additional_hits_in_already_covered_workpieces"]), (1, 1))
        tiny = next(r for r in summary if r["method"] == audit.FREE and r["stratum"] == "tiny")
        self.assertEqual((tiny["workpieces"], tiny["hit_workpieces"], tiny["positive_hits"]), (1, 1, 1))

    def test_synthetic_r4_checkpoint_reopens_as_r4_with_equal_start(self):
        head = rx.R4Head()
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=0)
        data = SimpleNamespace(
            distances=torch.tensor([[0., .1, .3], [.2, .4, .6]]),
            features=torch.ones(2, 3, 4),
        )
        with TemporaryDirectory() as directory:
            first = r3_train._checkpoint(head, optimizer, Path(directory), "r2", 0)
            with torch.no_grad():
                head.network[-1].bias.fill_(.5)
            final = r3_train._checkpoint(head, optimizer, Path(directory), "r2", 192)
            loaded_first, loaded_final = (r3_train.load_head(item, "cpu") for item in (first, final))
        self.assertIs(type(loaded_first), rx.R4Head)
        self.assertIs(type(loaded_final), rx.R4Head)
        self.assertFalse(any(parameter.requires_grad for parameter in loaded_final.parameters()))
        torch.testing.assert_close(loaded_first(data), data.distances.mean(0), rtol=0, atol=0)
        torch.testing.assert_close(loaded_final(data), data.distances.mean(0) + .5, rtol=0, atol=0)

    def test_accepted_training_receipt_pins_shared_initialization_and_exposure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_root = root / "manifests"
            attempt = root / "runs" / "synthetic" / "attempt-01"
            worker = attempt / "worker-0"
            training = worker / "r4"
            training.mkdir(parents=True)
            job = {"module": "full", "action": "r4"}
            manifests = dict.fromkeys(
                [*audit.e.file_names(audit.e.TRAIN), audit.e.TRAIN + "-masks.jsonl"], "fixture-pin",
            )
            source = {str(manifest_root / name): digest for name, digest in manifests.items()}

            def put(path, data):
                path.write_text(json.dumps(data) + "\n")
                return audit.e.digest(path)

            inventory = put(attempt / "source.json", {})
            configuration = put(attempt / "config.json", dict(
                spec={"jobs": [job]}, manifests=manifests, source_sha=inventory,
            ))
            put(attempt / "dispatch.json", {"passed": True})
            put(worker / "resolved.json", dict(job=job, parent_config=configuration))
            put(worker / "dispatch.json", {"accepted": True, "rc": 0})
            put(worker / "done.json", {"r4": True, "cache_writes": 0})
            exposure = put(training / "inputs.jsonl", {"fixture": True})
            with (training / "steps.jsonl").open("x") as stream:
                for step in range(1, 193):
                    audit.e.log(stream, step=step, images=8, modes={"r2": {}, "wide": {}})
            original = dict(
                seed=42, role="train", panel=audit.e.TRAIN, panel_rows=3072, mask_manifest={},
                masks_read=1536, eligible_images=1536, skipped_images=0, steps=192,
                full_batch=8, tail_images=0, positive_cells=4000, negative_cells=2000,
                positive_negative_pairs=200, optimizer="AdamW", lr=.001, weight_decay=0,
                cached_query_hits=1536, mask_stream_sha256=exposure, heads={},
            )
            modes = {}
            for mode in env.MODES:
                ckpt_dir = training / mode
                ckpt_dir.mkdir()
                head = rx.R4Head()
                optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=0)
                initial = r3_train._checkpoint(head, optimizer, ckpt_dir, mode, 0)
                with torch.no_grad():
                    head.network[-1].bias.fill_(.25)
                middle = r3_train._checkpoint(head, optimizer, ckpt_dir, mode, 96)
                final = r3_train._checkpoint(head, optimizer, ckpt_dir, mode, 192)
                modes[mode] = dict(checkpoints=[initial, middle, final], final=final, frozen=True)
                original["heads"][mode] = dict(checkpoints=[{"weights": initial["weights"]}])
            put(training / "r4.json", {
                **original, "family": "r4", "heads": modes,
                "steps_sha256": audit.e.digest(training / "steps.jsonl"),
            })
            with patch.object(audit.e, "ROOT", root), patch.object(audit.e, "MAN", manifest_root):
                loaded = audit._r4_heads(attempt, original, source)
                self.assertEqual(loaded.keys(), set(env.MODES))
                self.assertTrue(all(type(head) is rx.R4Head for pair in loaded.values() for head in pair))
                original["heads"]["r2"]["checkpoints"][0]["weights"] = "drift"
                with self.assertRaisesRegex(RuntimeError, "initialization"):
                    audit._r4_heads(attempt, original, source)
