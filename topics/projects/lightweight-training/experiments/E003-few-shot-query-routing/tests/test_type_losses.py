from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import engine as e
from lt import score_io
from lt.worker import task_ce
import panels
from type_losses import CODES, MODES, TypeLoss


def make_question(code):
    order = ["AK", score_io.NONE, "BX", "CH", "PS", "QS", "YW", "HS", "ZW"]
    letters = list("ABCDEFGHI")
    names = {letter: score_io.NAMES["type"][value] for letter, value in zip(letters, order, strict=True)}
    target = order.index(code)
    return dict(question_id="type", letters=letters, option_ids=dict(zip(letters, order, strict=True)),
                options=names, semantic_answer=code, answer=letters[target], target=target,
                prompt="\n".join(f"{letter}. {names[letter]}" for letter in letters))


class TypeLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.man = Path(cls.scratch.name)
        cls.rows, cls.masks = [], []
        questions = {code: {"type": make_question(code)} for code in ("HS", score_io.NONE)}
        for i in range(3072):
            visible = i % 2 == 0
            sha = f"{i + 1:064x}" if visible else ""
            row = dict(group_id=f"group-{i}", view_id=f"view-{i}", role="train",
                       visibility="visible" if visible else "normal",
                       mask_sha256=sha, mask_pixels=8 if visible else 0)
            code = "HS" if visible else score_io.NONE
            cls.rows.append(dict(row, code=code, questions=questions[code]))
            if visible:
                cls.masks.append(dict(row, mask_uri=f"archive.png#{sha}"))
        cls.path = cls.man / (e.TRAIN + ".jsonl")
        cls.path.write_text("".join(json.dumps(row) + "\n" for row in cls.rows))
        cls.mask_path = cls.man / (e.TRAIN + "-masks.jsonl")
        cls.mask_path.write_text("".join(json.dumps(mask) + "\n" for mask in cls.masks))

    def setUp(self):
        for patcher in (
            patch.object(e, "MAN", self.man),
            patch.dict(e.LOCK, {e.TRAIN: e.digest(self.path)}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cells = torch.tensor([3, 7, 99, 168, 255])
        self.feature = torch.arange(5 * 3584, dtype=torch.float32).reshape(5, 3584).sin()

    def apply(self, loss, *, row=None, cells=None, feature=None):
        row = self.rows[0] if row is None else row
        cells = self.cells if cells is None else cells
        feature = self.feature if feature is None else feature
        options = [13, 5, 11, 8, 3, 9, 0, 6, 4]
        packed = (None, None, options, None)
        two = ((None, None, [1, 2], None), dict(letters=["A", "B"], target=0))
        examples = [two, (packed, row["questions"]["type"]), two]
        logits = torch.arange(42, dtype=torch.float32).reshape(3, 14).mul(0.2).requires_grad_()
        ce = task_ce(logits, examples)
        value, info = loss.extra(row, cells, feature, logits, examples, ce)
        self.assertEqual(value.ndim, 0)
        json.dumps(info, allow_nan=False)
        return value, info, logits, ce, examples

    @staticmethod
    def mask(*positives):
        grid = np.zeros(256, dtype=bool)
        grid[list(positives)] = True
        return grid.reshape(16, 16)

    def test_type_ce_value_and_full_gradient(self):
        for mode in ("full_type", "specific_type"):
            with self.subTest(mode=mode), patch("r3_train._ordered_masks") as masks:
                loss = TypeLoss(mode, self.rows, 42, "cpu")
                masks.assert_not_called()
                self.assertIsNone(loss.classifier)
                value, info, logits, ce, examples = self.apply(loss)
                self.assertEqual(info, dict(active=True, loss=value.item(), positive=None, pool=None))
                opt = examples[1][0][2]
                keep = opt if mode == "full_type" else opt[:1] + opt[2:]
                i = keep.index(6)
                expected = -logits[1, keep].log_softmax(-1)[i]
                torch.testing.assert_close(value, expected)
                value.backward()
                grad = torch.zeros_like(logits)
                grad[1, keep] = logits.detach()[1, keep].softmax(-1)
                grad[1, 6] -= 1
                torch.testing.assert_close(logits.grad, grad)
                if mode == "full_type":
                    torch.testing.assert_close(value, ce[1])

    def test_pool_selection_dtype_values_and_gradients(self):
        for mode, expected_cells in (("pool_all", [3, 7, 99, 168, 255]),
                                     ("pool_positive", [7, 168])):
            with self.subTest(mode=mode), patch.object(panels, "training_mask_grid", return_value=self.mask(7, 168)):
                loss = TypeLoss(mode, self.rows, 42, "cpu")
                classifier = loss.classifier
                self.assertEqual(classifier.weight.dtype, torch.float32)
                self.assertEqual(classifier.weight.shape, (8, 3584))
                self.assertEqual(classifier.bias.shape, (8,))
                self.assertEqual(classifier.weight.count_nonzero().item(), 0)
                self.assertEqual(classifier.bias.count_nonzero().item(), 0)
                feature = self.feature.bfloat16().requires_grad_()
                value, info, logits, _, _ = self.apply(loss, feature=feature)
                self.assertAlmostEqual(value.item(), np.log(8), places=6)
                self.assertEqual(info, dict(active=True, loss=value.item(), positive=2, pool=expected_cells,
                                            mask_sha256=self.masks[0]["mask_sha256"]))
                value.backward()
                self.assertEqual(feature.grad.count_nonzero().item(), 0)
                self.assertIsNone(logits.grad)
                self.assertLess(classifier.bias.grad[CODES["HS"]].item(), 0)
                classifier.zero_grad()
                feature.grad = None
                with torch.no_grad():
                    classifier.weight[CODES["HS"]].copy_(torch.arange(3584).cos() * 0.0002)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    value, _, _, _, _ = self.apply(loss, feature=feature)
                selector = [self.cells.tolist().index(c) for c in expected_cells]
                expected = F.cross_entropy(classifier(F.layer_norm(feature[selector].float().mean(0),
                                                                    (3584,)).unsqueeze(0)),
                                           torch.tensor([CODES["HS"]]))
                self.assertEqual(value.dtype, torch.float32)
                torch.testing.assert_close(value, expected)
                value.backward()
                self.assertTrue((feature.grad[selector].abs().sum(1) > 0).all())
                dropped = sorted(set(range(len(self.cells))) - set(selector))
                self.assertEqual(feature.grad[dropped].count_nonzero().item(), 0)

    def test_random_pool_is_replayable_and_independent_of_positive_positions(self):
        rng = torch.random.get_rng_state()
        py_rng = random.getstate()
        loss = TypeLoss("pool_random", self.rows, 42, "cpu")
        cells = self.cells.tolist()
        generator = random.Random("42/group-0")
        expected = [cells[i] for i in sorted(generator.sample(range(len(cells)), 2))]
        other = [cell for cell in cells if cell not in expected][:2]
        with patch.object(panels, "training_mask_grid", side_effect=[self.mask(*other), self.mask(*expected)]):
            first = self.apply(loss)[1]
            second = self.apply(loss)[1]
        self.assertEqual(first["pool"], expected)
        self.assertEqual(second["pool"], expected)
        self.assertEqual(first["positive"], 2)
        self.assertEqual(second["positive"], 2)
        self.assertEqual(random.getstate(), py_rng)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)

    def test_inactive_rows_do_not_train_and_masks_are_read_lazily(self):
        for mode in MODES:
            with self.subTest(mode=mode), patch.object(panels, "training_mask_grid",
                                                       return_value=self.mask(12)) as decoder:
                loss = TypeLoss(mode, self.rows, 42, "cpu")
                decoder.assert_not_called()
                inactive = dict(active=False, loss=0.0, positive=None, pool=None)
                for row in (self.rows[1], self.rows[768]):
                    value, info, _, _, _ = self.apply(loss, row=row)
                    self.assertEqual(value.item(), 0.0)
                    self.assertFalse(value.requires_grad)
                    self.assertEqual(info, inactive)
                decoder.assert_not_called()
                if mode.startswith("pool_"):
                    value, info, _, _, _ = self.apply(loss)
                    self.assertEqual(value.item(), 0.0)
                    self.assertEqual(info, dict(inactive, positive=0, mask_sha256=self.masks[0]["mask_sha256"]))
                    decoder.assert_called_once_with(self.masks[0])

    def test_rejects_panel_order_and_runtime_mismatches(self):
        with self.assertRaisesRegex(RuntimeError, "panel identity or order"):
            TypeLoss("full_type", list(reversed(self.rows)), 42, "cpu")
        wrong_role = [dict(self.rows[0], role="design"), *self.rows[1:]]
        with self.assertRaisesRegex(RuntimeError, "locked training panel"):
            TypeLoss("pool_all", wrong_role, 42, "cpu")
        loss = TypeLoss("pool_all", self.rows, 42, "cpu")
        with patch.object(panels, "training_mask_grid") as decoder:
            with self.assertRaisesRegex(RuntimeError, "routed indices"):
                self.apply(loss, cells=torch.tensor([3, 7, 7, 168, 255]))
            with self.assertRaisesRegex(RuntimeError, "row identity"):
                self.apply(loss, row=dict(self.rows[0], mask_sha256="0" * 64))
            decoder.assert_not_called()

        loss = TypeLoss("specific_type", self.rows, 42, "cpu")
        _, _, logits, ce, examples = self.apply(loss)
        packed, question = examples[1]
        mismatched = deepcopy(question)
        mismatched["question_id"] = "wrong"
        examples[1] = packed, mismatched
        with self.assertRaisesRegex(RuntimeError, "question mismatch"):
            loss.extra(self.rows[0], self.cells, self.feature, logits, examples, ce)
        examples[1] = (None, None, packed[2][:-1], None), question
        with self.assertRaisesRegex(RuntimeError, "packed option mismatch"):
            loss.extra(self.rows[0], self.cells, self.feature, logits, examples, ce)
