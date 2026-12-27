"""Synthetic CPU checks for R123, using the R94 fixture and real native selector."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import budget_online as bo
import overlap_path as op
from test_overlap_path import Fixture


EXPECTED = [
    ("b109_Hnormal", 180, 180),
    ("b109_short", 72, 72),
    ("b109_H_short", 192, 72),
    ("b109_L_short", 72, 192),
    ("b109_Lnormal", 84, 84),
]


def _bind(f, arm):
    # Narrow CPU arrays replace only the pinned bank construction.
    def init(self, shared, schedule):
        assert shared is f and schedule == "r94_11"
        self.arm, self.raw, self.cut = schedule, shared.raw, shared.cut
        self.metadata = dict(shared.source.metadata)
        self.new_statistic_bytes = 0
        self.resident_bytes = self.metadata["tensor_bytes"] + 8
    with patch.object(op._Host, "__init__", init):
        return bo.bind(f, arm)


class BudgetOnlineTest(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(bo.ARMS, [r[0] for r in EXPECTED])
        self.assertIs(bo._Host.route, op._Host.route)
        for arm, low, high in EXPECTED:
            self.assertEqual(bo.needs(arm), ((8, 16, 24), ("merger",)))
            self.assertEqual((bo.budget(arm, "L"), bo.budget(arm, "H")), (low, high))
            with self.assertRaises(ValueError):
                bo.budget(arm, "U")
        for name in ("r94_11", "b109_L72", "b109_Hlo", "unknown"):
            with self.assertRaises(KeyError):
                bo.needs(name)
            with self.assertRaises(KeyError):
                bo.bind(None, name)
            with self.assertRaises(KeyError):
                bo.budget(name, "H")
        f = Fixture("r94_11", True)
        source = _bind(f, "b109_short")
        with self.assertRaises(AssertionError):
            source.route(f, object(), 72)

    def test_both_branches_true_steps_and_all_inspection_fields(self):
        classify, decide, select = op.r69.classify, bo.budget, op.native.select
        for low in (True, False):
            f = Fixture("r94_11", low)
            with f.mock(), torch.inference_mode():
                _, baseline, receipt = f.run()
                for arm, length_l, length_h in EXPECTED:
                    with self.subTest(arm=arm, low=low):
                        length = length_l if low else length_h
                        branch = "L" if low else "H"
                        events = []
                        def gate(*args):
                            result = classify(*args)
                            events.append(("classify", result[0]))
                            return result
                        def rule(policy, side):
                            events.append(("budget", policy, side))
                            return decide(policy, side)
                        def native(action, grid, k, gram, a, residual, *, trace):
                            events.append(("select", action, grid, k, residual is not None, trace))
                            return select(action, grid, k, gram, a, residual, trace=trace)
                        source = _bind(f, arm)
                        self.assertEqual(source.arm, "r94_11")
                        self.assertEqual(source.policy, arm)
                        self.assertEqual(source.metadata, f.source.metadata)
                        self.assertIs(source.raw, f.raw)
                        f.source = source
                        with patch.object(op.r69, "classify", gate), patch.object(bo, "budget", rule), \
                             patch.object(op.native, "select", native):
                            p, order, info = f.run()
                        self.assertEqual(events, [("classify", branch), ("budget", arm, branch),
                                                  ("select", receipt["action"], (24, 24), length, low, False)])
                        np.testing.assert_array_equal(order, baseline[:length])
                        expected = dict(receipt, steps=length, tracks={receipt["action"]: length})
                        self.assertEqual(info, expected)
                        self.assertFalse(p.blocks)
                        self.assertTrue(all(not block.hooks for block in f.vi.blocks))
                self.assertEqual(f.calls, 1 + len(EXPECTED))

    def test_timed_reclassifies_each_request_including_tie(self):
        f = Fixture("r94_11", True)
        f.source = _bind(f, "b109_H_short")
        with f.mock(), torch.inference_mode(), patch.object(op, "_inspect", side_effect=AssertionError):
            _, order, low = f.run(inspect=False)
            # Hold the synthetic request fixed and force an exact threshold tie.
            f.source.cut = np.float64(low["signals"]["pool"] / 8.)
            _, shorter, high = f.run(inspect=False)
            self.assertEqual(high["signals"]["cut"], high["signals"]["pool"])
            self.assertEqual((low["branch"], len(order)), ("L", 192))
            self.assertEqual((high["branch"], len(shorter)), ("H", 72))
            self.assertEqual(f.calls, 2)
            for info in (low, high):
                self.assertEqual(info["residual_used"], info["branch"] == "L")
                self.assertNotIn("overlap_audit", info)
                self.assertNotIn("maps_sha", info)
                self.assertNotIn("arm", info)
                self.assertNotIn("k", info)
                self.assertEqual(info["bank_bytes"], f.source.metadata["tensor_bytes"])
                self.assertEqual(info["upload_count"], 4)

    def test_abort_and_clean_retry(self):
        f = Fixture("r94_11", True)
        f.source = _bind(f, "b109_Lnormal")
        with f.mock(), torch.inference_mode():
            f.fail_at = 16
            with self.assertRaisesRegex(RuntimeError, "failed preparation"):
                f.run()
            f.fail_at = None
            with patch.object(op.native, "select", side_effect=RuntimeError("selector failed")):
                with self.assertRaisesRegex(RuntimeError, "selector failed"):
                    f.run()
            self.assertFalse(f.request.pending or f.request.maps or f.request.blocks)
            self.assertTrue(all(not block.hooks for block in f.vi.blocks))
            for stream in (f.main, f.copy, f.search):
                self.assertEqual(stream.drained, 2)
            _, order, info = f.run()
            self.assertEqual((len(order), info["steps"], f.calls), (84, 84, 3))


if __name__ == "__main__":
    unittest.main()
