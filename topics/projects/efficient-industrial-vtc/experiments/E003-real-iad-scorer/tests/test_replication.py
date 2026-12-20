"""Checks for matched, same-seed S0 training."""
import unittest

import torch

from replication import paired_epoch, same_state


class RepeatTests(unittest.TestCase):
    def test_losses_and_outputs_have_separate_comparisons(self):
        v = dict(loss=.12, logits_sha256="f" * 64, metrics={"AP": .5})
        row = dict(epoch=1, step=256, learning_rate=.0005, train_loss=.1, validation=v,
                   model=dict(sha256="1" * 64))
        b = dict(row, validation=dict(v, loss=.13, logits_sha256="a" * 64))
        report = paired_epoch("local", row, b)
        self.assertTrue(report["train_equal"] and report["metrics_equal"] and report["checkpoint_equal"])
        self.assertFalse(report["val_equal"] or report["logits_equal"])
        with self.assertRaisesRegex(ValueError, "step"):
            paired_epoch("local", row, dict(b, step=512))

    def test_state_compares_keys_tensors_dtypes_and_nested_records(self):
        left = {"x": ([torch.ones(3)], 3)}
        self.assertTrue(same_state(left, {"x": ([torch.ones(3)], 3)}))
        self.assertFalse(same_state(left, {"y": ([torch.ones(3)], 3)}))
        self.assertFalse(same_state(left, {"x": ([torch.ones(3).double()], 3)}))
        self.assertFalse(same_state(left, {"x": ([torch.zeros(3)], 3)}))
