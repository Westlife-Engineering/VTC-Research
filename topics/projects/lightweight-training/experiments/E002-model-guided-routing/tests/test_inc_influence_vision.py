"""V6. Native 32-block Qwen on a synthetic image with reduced channel widths."""
import copy
import json
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

from e002 import inc_influence_vision as v, qwen as native, vision
from e002.runlog import tensor_digest


class Host:
    device = torch.device("cpu")
    features = native.QwenHost.features

    def __init__(self):
        cfg = qwen.Qwen2_5_VLVisionConfig(hidden_size=8, intermediate_size=16, out_hidden_size=12,
                                         num_heads=2, attn_implementation="sdpa")
        self.vi = qwen.Qwen2_5_VisionTransformerPretrainedModel(cfg).eval().bfloat16().requires_grad_(False)
        self.inverse = self.vi.get_window_index(torch.tensor(vision.GRID))[0].argsort()


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(604)
            cls.host = Host()
            cls.pixels = torch.randn(2304, 1176).bfloat16(), torch.tensor(vision.GRID)

    def setUp(self):
        for p in (patch.multiple(v.sender, HIDDEN=8, WIDTH=12, HEADS=2),
                  patch.multiple(native, HIDDEN=8, WIDTH=12)):
            p.start()
            self.addCleanup(p.stop)

    @torch.no_grad()
    def test_one_pass_matches_native_and_reconstructed_inputs(self):
        vi = self.host.vi
        natural = self.host.features(*self.pixels)
        calls = []
        with vi.register_forward_hook(lambda *args: calls.append(1)):
            features, captured, trace = v.stock(self.host, self.pixels)
        self.assertEqual(calls, [1])
        self.assertEqual(set(features), set(natural))
        for name, target in natural.items():
            self.assertTrue(torch.equal(features[name].view(torch.uint8), target.view(torch.uint8)), name)
            digest = trace["z"] if name == "z" else trace["taps"][name]
            self.assertEqual(digest, tensor_digest(target))
        self.assertEqual(trace["pixels"], tensor_digest(self.pixels[0]))
        self.assertEqual(tuple(captured), (8, 16, 24, 32))

        # Independent inputs from unobserved raster taps, stock norm, projection and RoPE.
        _, pos, _, _, order = vision.prefix(vi, *self.pixels)
        self.assertEqual(trace["layout"]["order"], tensor_digest(order))
        for i, observed in captured.items():
            b = vi.blocks[i-1]
            x = natural[f"h{i-1}"][order].reshape(2304, 8)
            q, k, val = b.attn.qkv(b.norm1(x)).reshape(2304, 3, 2, 4).unbind(1)
            q, k = qwen.apply_rotary_pos_emb_vision(q, k, *pos)
            self.assertEqual(set(observed), set("qkv"))
            for key, expected in zip("qkv", (q, k, val)):
                actual = observed[key]
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual.view(torch.uint8),
                                            expected.reshape(2304, 8).view(torch.uint8)), (i, key))
                self.assertEqual(trace["layers"][str(i)][key], tensor_digest(actual))
        v.check_trace(json.loads(json.dumps(trace, allow_nan=False)))

    def test_certificate_corruption(self):
        trace = v.stock(self.host, self.pixels)[2]
        for path, value in [(("layout", "xy"), "0"*64), (("layout", "local", 3), 128),
                            (("taps", "h15"), trace["taps"]["h16"]),
                            (("layers", "24", "sdpa"), [1152, 1152]),
                            (("layers", "32", "v"), trace["layers"]["8"]["v"])]:
            bad = node = copy.deepcopy(trace)
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.check_trace(bad)

    def test_drift_and_hook_cleanup(self):
        vi = self.host.vi

        def hooks():
            return [(list(m._forward_hooks), list(m._forward_pre_hooks)) for m in vi.modules()]

        before = hooks()
        with vi.blocks[23].attn.proj.register_forward_pre_hook(lambda m, a: (a[0].roll(1, 0),)):
            with self.assertRaisesRegex(ValueError, "SDPA result"):
                v.stock(self.host, self.pixels)
        self.assertEqual(before, hooks())

        original = qwen.apply_rotary_pos_emb_vision

        def disturbed(*args, **kwargs):
            q, k = original(*args, **kwargs)
            return q, k.roll(1, 0)

        with patch.object(qwen, "apply_rotary_pos_emb_vision", disturbed):
            with self.assertRaisesRegex(ValueError, "SDPA routing k"):
                v.stock(self.host, self.pixels)
        self.assertEqual(before, hooks())

    def test_wrong_grid_inverse_or_unfrozen(self):
        with self.assertRaisesRegex(ValueError, "one 672"):
            v.stock(self.host, (self.pixels[0], torch.tensor([[1, 24, 96]])))
        with patch.object(self.host, "inverse", self.host.inverse.roll(16)):
            with self.assertRaisesRegex(ValueError, "host inverse"):
                v.stock(self.host, self.pixels)
        with patch.object(self.host.vi.blocks[31], "training", True):
            with self.assertRaisesRegex(ValueError, "frozen"):
                v.stock(self.host, self.pixels)


if __name__ == "__main__":
    unittest.main()
