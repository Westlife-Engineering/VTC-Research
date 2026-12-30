"""M8 CPU regression tests on a synthetic BF16 tower."""
from contextlib import ExitStack
from copy import deepcopy
import json
import unittest
from unittest.mock import patch as mock_patch

import torch
from torch.nn.functional import layer_norm

from e002 import inc_compact_vision as m, inc_mlp_hook as m7
from e002.runlog import tensor_digest
from tests.test_inc_mlp_hook import tower


def forward(vi, x):
    # The attention stand-in and residual both retain all four slots.
    for block in vi.blocks[24:32]:
        x = x + x.roll(1, 0) / 8
        x = x + block.mlp(layer_norm(x, (8,)))
    return x


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


class CompactTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(913)
            self.vi, self.x = tower(), torch.randn(2304, 8).bfloat16()

    def clean(self):
        for block in self.vi.blocks:
            self.assertNotIn("forward", vars(block.mlp))
            for proj in block.mlp.children():
                self.assertFalse(proj._forward_hooks)

    @torch.inference_mode()
    def test_m7_anchors(self):
        for mode in ("a", "b"):
            with m7.patch(self.vi, mode, False) as old:
                ref = forward(self.vi, self.x)
            with m.patch(self.vi, mode) as trace:
                actual = forward(self.vi, self.x)
            self.assertTrue(same(actual, ref))
            self.assertEqual(m.validate(trace, mode)["rows"], 7*2304)
            for z, prev in zip(trace, old, strict=True):
                for key in ("input", "output_new"):
                    self.assertEqual(z["m7"][key], prev["sha256"][key])
            self.clean()

    @torch.inference_mode()
    def test_independent_projection_counts_and_timing_path(self):
        self.assertEqual(m.MODES, ("a", "b", "c", "i"))
        for mode in m.MODES:
            n = {"a":[2304], "b":[2304], "c":[576], "i":[]}[mode]
            for audit in (True, False):
                with self.subTest(mode=mode, audit=audit), ExitStack() as stack:
                    recorded = {}
                    for layer in range(24, 33):
                        for name in ("gate", "up", "down"):
                            rows = recorded[layer, name] = []
                            proj = getattr(self.vi.blocks[layer-1].mlp, name + "_proj")
                            stack.enter_context(proj.register_forward_hook(
                                lambda mod, args, out, log=rows: log.append(len(args[0]))))
                    if not audit:
                        for target in (m, "_digest"), (m, "_capture"), (torch.Tensor, "cpu"), (torch.Tensor, "item"):
                            stack.enter_context(mock_patch.object(*target, side_effect=AssertionError))
                    with m.patch(self.vi, mode, audit) as trace:
                        y = forward(self.vi, self.x)
                    extra = [2304] if audit and mode == "c" else []
                    for (layer, name), rows in recorded.items():
                        self.assertEqual(rows, [] if layer == 24 else [2304] if layer == 32 else n + extra)
                    if audit:
                        audited = y
                        stats = m.validate(json.loads(json.dumps(trace, allow_nan=False)), mode)
                        self.assertEqual(stats["check_rows"], 7*sum(extra))
                    else:
                        self.assertEqual(trace, [])
                        self.assertTrue(same(y, audited))
                self.clean()

    @torch.inference_mode()
    def test_short_reference_is_local_and_never_returned(self):
        # Force the first short GEMM path to differ, then check every reference
        # against the corresponding input on the perturbed trajectory.
        first = self.vi.blocks[24].mlp
        original = first.forward

        def shifted(x):
            y = original(x)
            if len(x) == 576:
                y[0, 0] = 9
            return y

        first.forward = shifted
        with m.patch(self.vi, "c") as trace:
            actual = forward(self.vi, self.x)
        self.assertIs(first.forward, shifted)
        del first.forward
        x = self.x
        for z, block in zip(trace, self.vi.blocks[24:31], strict=True):
            x = x + x.roll(1, 0) / 8
            q = layer_norm(x, (8,))
            mean = q.reshape(576, 4, 8).float().mean(1).bfloat16()
            full = block.mlp(mean.repeat_interleave(4, 0))
            short = (shifted if z["layer"] == 25 else block.mlp)(mean).repeat_interleave(4, 0)
            self.assertEqual(z["sha256"], dict(input=tensor_digest(q), mean=tensor_digest(mean),
                             output=tensor_digest(short), reference=tensor_digest(full)))
            d = full.float() - short.float()
            self.assertEqual(z["error"]["max_abs"], float(d.abs().max()))
            self.assertAlmostEqual(z["error"]["relative_l2"], float(d.norm()/full.float().norm()), places=5)
            x = x + short
        x = x + x.roll(1, 0) / 8
        self.assertTrue(same(actual, x + self.vi.blocks[31].mlp(layer_norm(x, (8,)))))
        stats = m.validate(trace, "c")
        self.assertEqual(stats["rows"], 7*576)
        self.assertGreaterEqual(stats["changed_rows"], 4)
        self.assertGreaterEqual(stats["different_layers"], 1)
        self.clean()

    @torch.inference_mode()
    def test_restore_and_reject_invalid_paths(self):
        for invalid in (self.x.float(), self.x.repeat(2, 1), self.x * float("nan")):
            with self.assertRaises(ValueError), m.patch(self.vi, "c"):
                self.vi.blocks[24].mlp(invalid)
            self.clean()
        with self.assertRaisesRegex(RuntimeError, "injected"), m.patch(self.vi, "c"):
            self.vi.blocks[24].mlp(self.x)
            raise RuntimeError("injected")
        self.clean()
        with self.assertRaises(ValueError), m.patch(self.vi, "i", False):
            forward(self.vi, self.x)
            forward(self.vi, self.x)
        self.clean()
        with self.assertRaises(ValueError), m.patch(self.vi, "b"):
            self.vi.blocks[24].mlp(self.x)
        self.clean()

    @torch.inference_mode()
    def test_corrupted_trace(self):
        with m.patch(self.vi, "c") as trace:
            forward(self.vi, self.x)
        for key, value in (("calls", {}), ("check_calls", {}), ("rows", 2304), ("mode", "b"),
                           ("sha256", {}), ("layer", 32), ("width", 12),
                           ("error", dict(trace[0]["error"], relative_l2=float("nan")))):
            broken = deepcopy(trace)
            broken[0][key] = value
            with self.assertRaises(ValueError):
                m.validate(broken, "c")
        with m.patch(self.vi, "i") as skip:
            forward(self.vi, self.x)
        skip[0]["sha256"]["output"] = "0" * 64
        with self.assertRaises(ValueError):
            m.validate(skip, "i")


if __name__ == "__main__":
    unittest.main()
