import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

import engine
import panels
import r3_train
import routing


class FakeHost:
    def __init__(self, features):
        self.device = torch.device("cpu")
        self.model = nn.Linear(3, 3).requires_grad_(False)
        self.hits = 0
        self.writes = 0
        self.views = []
        self.data = features

    def features(self, image, view, sha256, *, must_hit):
        if not must_hit:
            raise AssertionError("test feature cache must be read-only")
        self.views.append(view)
        self.hits += 1
        return {"h16": self.data[view]}


class FakeBank:
    def __init__(self, supports):
        self.supports = supports
        self.queries = []

    def get(self, row, which):
        if which != "AB":
            raise AssertionError("test training requires both locked support slots")
        self.queries.append(row["view_id"])
        return None, self.supports, ["a", "b"]


class R3TrainTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifests = self.root / "manifests"
        self.manifests.mkdir()
        self.out = self.root / "train"
        self.out.mkdir()

        rng = torch.Generator().manual_seed(23)
        self.rows, self.masks, features = [], [], {}
        for i in range(12):
            visible = i not in (0, 6)
            record = dict(group_id=f"group-{i}", view_id=f"view-{i}", role="train",
                          visibility="visible" if visible else "normal",
                          mask_sha256=f"{i:064x}" if visible else "", mask_pixels=25 if visible else 0)
            row = dict(**record, image=f"query-{i}", image_sha256=f"{100 + i:064x}",
                       refs=[("A", "a", "aaa"), ("B", "b", "bbb")])
            self.rows.append(row)
            if visible:
                self.masks.append(dict(**record, mask_uri="mask.png#" + record["mask_sha256"]))
                features[row["view_id"]] = torch.randn(256, 4, 5, generator=rng).bfloat16()

        self.mask_path = self.manifests / (engine.TRAIN + "-masks.jsonl")
        self.write_masks()
        self.host = FakeHost(features)
        self.bank = FakeBank([routing.prepare(torch.randn(256, 4, 5, generator=rng))
                              for _ in range(2)])
        for patcher in (
            patch.object(engine, "MAN", self.manifests),
            patch.multiple(r3_train, _ROWS=len(self.rows), _VISIBLE=len(self.masks)),
            patch.object(panels, "training_mask_grid", side_effect=self.mask_grid),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_masks(self):
        # Reverse the mask file to verify the train panel controls exposure order.
        self.mask_path.write_text("".join(json.dumps(row) + "\n" for row in reversed(self.masks)))

    @staticmethod
    def mask_grid(record):
        i = int(record["view_id"].split("-")[-1])
        grid = torch.zeros(16, 16, dtype=torch.bool)
        if i == 3:
            grid.fill_(True)
        else:
            grid[i, i] = True
            grid[i, i + 1] = True
        return grid.numpy()

    def test_trains_three_heads_and_uses_real_tail_batch_size(self):
        version = [p._version for p in self.host.model.parameters()]
        result = r3_train.train(self.host, self.rows, self.bank, self.out)
        self.assertEqual(result, engine.read(self.out / "r3.json"))
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["panel_rows"], 12)
        self.assertEqual(result["masks_read"], 10)
        self.assertEqual(result["eligible_images"], 9)
        self.assertEqual(result["skipped_images"], 1)
        self.assertEqual(result["tail_images"], 1)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["cached_query_hits"], 9)
        self.assertEqual(result["positive_cells"], 18)
        self.assertEqual(result["positive_negative_pairs"], 18 * 254)
        self.assertEqual(result["periphery_views"], 2)
        self.assertIsNone(result["memory_bytes"]["start"])
        self.assertIsNone(result["memory_bytes"]["end"])
        inputs = list(engine.lines(self.out / "inputs.jsonl"))
        expected_views = [row["view_id"] for row in self.rows if row["visibility"] == "visible"]
        self.assertEqual([item["view_id"] for item in inputs], expected_views)
        self.assertEqual(self.host.views, [view for view in expected_views if view != "view-3"])
        self.assertEqual(self.host.views, self.bank.queries)
        self.assertEqual(self.host.writes, 0)
        self.assertEqual([p._version for p in self.host.model.parameters()], version)
        self.assertTrue(all(p.grad is None for p in self.host.model.parameters()))

        steps = list(engine.lines(self.out / "steps.jsonl"))
        self.assertEqual([step["images"] for step in steps], [8, 1])
        self.assertEqual([step["step"] for step in steps], [1, 2])
        self.assertEqual(result["steps_sha256"], panels.digest(self.out / "steps.jsonl"))
        initial, final = set(), set()
        for mode, records in result["heads"].items():
            with self.subTest(mode=mode):
                self.assertEqual(records["initial_control"]["max_weight_error"], 0.0)
                self.assertEqual(records["initial_control"]["max_score_error"], 0.0)
                self.assertEqual(records["nonzero_gradient_steps"], 2)
                expected = (steps[0]["modes"][mode]["loss"] * 8 + steps[1]["modes"][mode]["loss"]) / 9
                self.assertEqual(records["mean_loss"], expected)
                self.assertEqual([item["step"] for item in records["checkpoints"]], [0, 2])
                initial.add(records["checkpoints"][0]["weights"])
                final.add(records["final"]["weights"])
                head = r3_train.load_head(records["final"], self.host.device)
                self.assertFalse(head.training)
                self.assertTrue(all(not param.requires_grad for param in head.parameters()))
                self.assertEqual(engine.weights(head), records["final"]["weights"])
        self.assertEqual(len(initial), 1)
        self.assertEqual(len(final), 3)
        bad = dict(result["heads"]["r2"]["final"], sha256="0" * 64)
        with self.assertRaisesRegex(RuntimeError, "checkpoint digest"):
            r3_train.load_head(bad, self.host.device)

    def test_matched_additive_controls(self):
        import routing_extra
        result=r3_train.train(self.host, self.rows, self.bank, self.out, family='r4')
        self.assertEqual(result,engine.read(self.out/'r4.json'))
        self.assertEqual(result['eligible_images'],9)
        self.assertEqual(set(result['heads']),{'r2','wide'})
        for h in result['heads'].values():
            self.assertEqual(h['initial_control']['max_score_error'],0.)
            self.assertEqual(h['parameters'],97)
            self.assertIsInstance(r3_train.load_head(h['final'],'cpu'),routing_extra.R4Head)
            with self.assertRaisesRegex(RuntimeError,'family'):
                r3_train.load_head(dict(h['final'],family='r3'),'cpu')

    def test_rejects_mask_drift_before_forward(self):
        self.masks[0]["mask_pixels"] += 1
        self.write_masks()
        with self.assertRaisesRegex(RuntimeError, "mask identity"):
            r3_train.train(self.host, self.rows, self.bank, self.out)
        self.assertEqual(self.host.hits, 0)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_rejects_wrong_role_before_forward(self):
        self.rows[-1]["role"] = "design"
        with self.assertRaisesRegex(RuntimeError, "full locked training panel"):
            r3_train.train(self.host, self.rows, self.bank, self.out)
        self.assertEqual(self.host.hits, 0)
