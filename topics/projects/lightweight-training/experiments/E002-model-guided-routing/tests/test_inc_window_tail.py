"""CPU-only Qwen geometry fixture with position-dependent local and global mixing."""
import json
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from e002 import inc_window_tail as wt
from e002.runlog import tensor_digest


def window(cell):
    return 6*(cell//96) + (cell%24)//4


ORDER = torch.tensor(sorted(range(576), key=window))
ROTARY = (torch.arange(2304)[:, None].float()/71).contiguous()
IDS = [575, 24, 48, 23, 0, 73, 1, 2, 3, 303, 114, 109,
       115, 387, 101, 99, 96, 192, 503, 377, 222, 404, 119, 201]


class Block(nn.Module):
    drift = False

    def __init__(self, number):
        super().__init__()
        self.number = number
        self.inputs = []

    def forward(self, x, cu_seqlens, position_embeddings):
        n = len(x)
        self.inputs.append(n)
        span = n if self.number % 8 == 0 else 64
        assert cu_seqlens.dtype == torch.int32
        assert cu_seqlens.tolist() == list(range(0, n+1, span))
        cos, sin = position_embeddings
        assert len(cos) == len(sin) == n
        y = x[:, 0].float()
        if self.number in (16, 24):
            y = y + self.number/8
        elif self.number in (25, 32):
            y = y + y.view(-1, span).mean(1).repeat_interleave(span) + cos[:, 0] - 3*sin[:, 0]
        elif self.number == 31 and self.drift and n < 2304:
            y = y + 1
        return y.bfloat16()[:, None].expand(-1, 1280)


def merger(x):
    # Distinguish all four sub-patches, including their order.
    value = (x[:, 0].float().reshape(-1, 4)*torch.arange(1, 5)).sum(1)
    return value.bfloat16()[:, None].expand(-1, 3584)


def fixture():
    vi = SimpleNamespace(
        blocks=[Block(i) for i in range(1, 33)], fullatt_block_indexes=[7, 15, 23, 31],
        spatial_merge_unit=4, dtype=torch.bfloat16, merger=merger,
        patch_embed=lambda px: px[:, :1].expand(-1, 1280), rot_pos_emb=lambda grid: ROTARY,
        get_window_index=lambda grid: (ORDER, [0] + list(range(0, 2305, 64)) + [2304]))
    pixels = (torch.arange(2304).remainder(19).bfloat16()[:, None].expand(-1, 1176),
              torch.tensor([[1, 48, 48]]))
    return SimpleNamespace(vi=vi, inverse=ORDER.argsort()), pixels


def dense(pixels):
    # Independent raster computation without using the compact or replay helpers.
    values = pixels[0][:, 0].float().view(576, 4)
    angles = ROTARY.view(576, 4)
    h16 = values+2
    h24 = h16+3
    means = h24.view(6, 4, 6, 4, 4).mean((1, 3, 4))
    local = means.repeat_interleave(4, 0).repeat_interleave(4, 1).reshape(-1, 1)
    h31 = (h24 + local + angles.cos() - 3*angles.sin()).bfloat16().float()
    h32 = (h31 + h31.mean() + angles.cos() - 3*angles.sin()).bfloat16()
    taps = {name: t.bfloat16().unsqueeze(-1).expand(-1, -1, 1280)
            for name, t in (("h16", h16), ("h24", h24), ("h31", h31))}
    return dict(taps, z=merger(h32.reshape(-1, 1)))


class WindowTail(unittest.TestCase):
    def setUp(self):
        self.host, self.pixels = fixture()
        self.full = dense(self.pixels)
        self.state = wt.begin(self.host, self.pixels)
        self.ref = torch.zeros_like(self.full["h31"])

    def test_taps_windows_rope_and_reference_fill(self):
        for k in (12, 24):
            ids = IDS[:k]
            wins = sorted(set(map(window, ids)))
            keep = torch.tensor([window(i) in wins for i in range(576)])
            n = 64*len(wins)
            tail = wt.candidates(self.host, self.state, ids, self.ref)
            self.assertEqual(tail.info["windows"], wins)
            self.assertEqual(tail.info["cells"], ids)
            self.assertEqual(tail.info["traces"], dict(local=[n]*7, sparse=[n]*2, support=[2304]*2))
            self.assertEqual(tail.info["hashes"]["sparse"], tensor_digest(tail.sparse))
            self.assertEqual(self.state.info["traces"], dict(prefix=[2304]*24))
            for i, blk in enumerate(self.host.vi.blocks):
                expected = [2304] if i < 24 else [n] if i < 31 else [n, 2304]
                self.assertEqual(blk.inputs[-len(expected):], expected)

            native = ORDER[keep[ORDER]]
            angles = ROTARY.reshape(576, 4)[native].reshape(-1, 1).expand(-1, 2)
            for part, expected in zip(tail.local.position, (angles.cos(), angles.sin())):
                self.assertTrue(torch.equal(part, expected))
            self.assertTrue(torch.equal(tail.local.h31, self.full["h31"][native].reshape(n, -1)))
            h31 = self.full["h31"][:, :, 0].float()
            for actual, mean in ((tail.sparse, h31[keep].mean()), (tail.support, (h31*keep[:, None]).mean())):
                a = ROTARY.view(576, 4)[ids]
                expected = (h31[ids] + mean + a.cos() - 3*a.sin()).bfloat16()
                self.assertTrue(torch.equal(actual, merger(expected.reshape(-1, 1))))
            self.assertTrue(torch.equal(self.ref, torch.zeros_like(self.ref)))
            control, info = wt.audit(self.host, self.state, tail, self.full)
            self.assertTrue(torch.equal(control, self.full["z"][ids]))
            for key in ("h16", "h24", "h31", "all_h31", "all_z", "control"):
                self.assertEqual(info[key]["changed"], 0)
            self.assertEqual(info["traces"], dict(control=[2304]*2, all_local=[2304]*7, all=[2304]*2))
            self.assertEqual(info["hashes"]["all_z"], info["hashes"]["full_z"])
            self.assertEqual(info["hashes"]["all_h31"], info["hashes"]["full_h31"])
            self.assertEqual(info["support_outer_h31"]["changed_rows"], 2304-n)
            self.assertNotEqual(info["sparse"]["changed_rows"], 0)
            self.assertNotEqual(info["support"]["changed_rows"], 0)
            json.dumps([self.state.info, tail.info, info], allow_nan=False)

    def test_only_sparse_one_window_and_no_recording(self):
        with patch.object(wt, "tensor_digest", side_effect=AssertionError("unexpected digest")):
            state = wt.begin(self.host, self.pixels, record=False)
            z = wt.sparse(self.host, state, torch.tensor([575, 574, 551]))
        for block in self.host.vi.blocks[24:]:
            self.assertEqual(block.inputs, [64])
        other = wt.candidates(self.host, state, [575, 574, 551], self.ref+42)
        self.assertTrue(torch.equal(z, other.sparse))

    def test_small_shape_numerics_are_recorded_and_dense_drift_fails(self):
        self.host.vi.blocks[30].drift = True
        tail = wt.candidates(self.host, self.state, IDS, self.ref)
        _, info = wt.audit(self.host, self.state, tail, self.full)
        self.assertGreater(info["h31"]["max_abs"], 0)
        self.assertEqual(info["h31"]["changed_rows"], tail.info["n_windows"]*64)
        self.assertGreater(info["control"]["changed"], 0)
        bad = dict(self.full, z=self.full["z"].clone())
        bad["z"][90, 0] += 10
        with self.assertRaisesRegex(ValueError, "full replay drift at z"):
            wt.audit(self.host, self.state, tail, bad)

    def test_invalid_inputs(self):
        for bad in ([], [1, 1], [576], [-1], [[7]], [1.2]):
            with self.assertRaises(ValueError):
                wt.sparse(self.host, self.state, bad)
        with self.assertRaisesRegex(ValueError, "raster H31"):
            wt.candidates(self.host, self.state, IDS, self.ref.flatten(0, 1))
        self.host.vi.get_window_index = lambda grid: (ORDER.roll(1), list(range(0, 2305, 64)))
        with self.assertRaisesRegex(ValueError, "window geometry"):
            wt.begin(self.host, self.pixels)

    def test_installed_native_geometry_and_forward(self):
        # Keep synthetic CPU blocks but exercise the installed library's actual window
        # padding, 2-D RoPE, forward order and inverse. No weight files are touched.
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel as Tower, Qwen2_5_VisionRotaryEmbedding)
        host = self.host
        vi = host.vi
        vi.window_size, vi.patch_size, vi.spatial_merge_size = 112, 14, 2
        vi.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(40)
        vi.rot_pos_emb = MethodType(Tower.rot_pos_emb, vi)
        vi.get_window_index = MethodType(Tower.get_window_index, vi)
        state = wt.begin(host, self.pixels)
        self.assertEqual(state.position[0].shape, (2304, 80))
        full = {}

        def tap(number):
            def collect(module, args, output):
                full[f"h{number}"] = output.reshape(576, 4, 1280)[host.inverse]
            return collect

        hooks = [vi.blocks[k-1].register_forward_hook(tap(k)) for k in (16, 24, 31)]
        try:
            full["z"] = Tower.forward(vi, *self.pixels)
        finally:
            for hook in hooks:
                hook.remove()
        for ids in (IDS[:12], IDS, list(range(576))):
            tail = wt.candidates(host, state, ids, self.ref)
            control, info = wt.audit(host, state, tail, full)
            self.assertTrue(torch.equal(control, full["z"][ids]))
            if len(ids) == 576:
                self.assertEqual(info["support_outer_h31"]["total"], 0)
                self.assertTrue(torch.equal(tail.sparse, tail.support))


if __name__ == "__main__":
    unittest.main()
