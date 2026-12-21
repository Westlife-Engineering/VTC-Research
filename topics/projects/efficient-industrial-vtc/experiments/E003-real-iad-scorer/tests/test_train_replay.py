"""S0 training-cache replay uses original checkpoints without additional fitting."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

import train_replay as tr
import train_replay_summary as sc


class ReplayTests(TestCase):
    def test_no_gradient_and_tail_batch(self):
        data = torch.arange(34.).reshape(17, 2, 1).requires_grad_()
        split = SimpleNamespace(ids=tuple(range(17)), rows=data, coverage=torch.empty(17, 2))
        out = tr.forward(lambda x, grid: x[..., 0] * 2., split, torch.device("cpu"))
        self.assertFalse(out.requires_grad)
        self.assertTrue(torch.equal(data[..., 0] * 2., out))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            tr.forward(lambda x, grid: x[..., 0] * float("nan"), split, torch.device("cpu"))

    def test_frozen_validation_replay(self):
        scores = torch.tensor([[0., 2.], [-1., 4.]])
        binary = tr.payload(scores)
        digest = tr.sha_bytes(binary)
        file = f"logits-epoch-04-{digest}.f32le"
        item = dict(epoch=4, validation=dict(logits_file=file, logits_sha256=digest))
        with TemporaryDirectory() as temp:
            block = SimpleNamespace(directory=Path(temp))
            path = block.directory / file
            path.write_bytes(binary)
            tr.verified_design(scores, block, item)
            with self.assertRaises(ValueError):
                tr.verified_design(-scores, block, item)
            path.write_bytes(binary[:-1])
            with self.assertRaises(ValueError):
                tr.verified_design(scores, block, item)

    def test_population_and_visibility(self):
        scores = np.array([[2., -1.], [-2., 0.], [3., 0.]], dtype="f")
        target = np.array([[True, False], [False, False], [False, False]])
        states = np.array(["visible", "normal", "invisible"])
        all_views, comparable = sc.score(scores, target, states)
        self.assertEqual((all_views["max_n"], all_views["max_fp"], all_views["max_equal"]), (3, 1, 1))
        self.assertEqual(all_views["max_auroc"], .5)
        self.assertEqual(comparable["max_auroc"], 1.)
        self.assertEqual(comparable["grid_accuracy"], 1.)
        self.assertEqual((comparable["grid_n"], comparable["max_n"]), (4, 2))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(scores).double(), torch.tensor(target).double(), pos_weight=torch.tensor(20.))
        self.assertAlmostEqual(float(loss), all_views["replay_bce"])
        with self.assertRaises(ValueError):
            list(sc.score(scores, target[::-1], states))
        with self.assertRaises(ValueError):
            list(sc.score(scores, target, np.array(["visible", "normal", "other"])))

    def test_invalid_run(self):
        with self.assertRaises(ValueError):
            sc.verified(Path("/tmp"), "../jobs", "e" * 64)

    def test_isolate_retries(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for ident in ("interrupted", "done"):
                sub = root / "jobs" / ident
                sub.mkdir(parents=True)
                meta = dict(run_id=ident, stage="train_replay", device="GPU-a",
                            cmd=["-m", "train_replay", ident])
                (sub / "request.json").write_bytes(tr.canonical(meta))
                selected = tr.job_directory(root, ident, "GPU-a")
                self.assertEqual(selected, sub)
                (selected / "scores").mkdir()
            for ident, gpu in (("interrupted", "GPU-b"), ("../jobs/done", "GPU-a")):
                with self.assertRaises(ValueError):
                    tr.job_directory(root, ident, gpu)
