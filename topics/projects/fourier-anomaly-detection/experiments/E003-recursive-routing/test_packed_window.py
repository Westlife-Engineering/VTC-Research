"""Synthetic CPU-only R138 tests. No Transformers import, images, weights or GPU."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import mask_reuse as mr
import packed_window as pw


class Layout(unittest.TestCase):
    def test_full_raster_and_non_contiguous_input(self):
        x = torch.arange(2304*16*80, dtype=torch.int32).reshape(2304, 16, 80).transpose(0, 1)
        y = pw._pack(x)
        self.assertEqual(y.shape, (576, 64, 80))
        for j in range(36):
            self.assertTrue(torch.equal(y[16*j:16*(j+1)], x[:, 64*j:64*(j+1)]))
        self.assertTrue(torch.equal(pw._restore(y), x))
        with self.assertRaises(AssertionError):
            pw._pack(x[:, :-1])

    def test_two_window_softmax_and_drift(self):
        # Zero logits give the mean of each head within the same window.
        q = torch.zeros((16, 128, 4), dtype=torch.float32)
        values = torch.arange(q.numel(), dtype=q.dtype).reshape_as(q)
        ref = pw._reference64((q, q, values), [0, 64, 128])
        actual = pw._restore(F.scaled_dot_product_attention(
            pw._pack(q), pw._pack(q), pw._pack(values), torch.ones(1,64,64,dtype=torch.bool),
            dropout_p=0.0))
        for start in (0, 64):
            expected = values[:, start:start+64].mean(1, keepdim=True).expand(-1,64,-1)
            self.assertTrue(torch.equal(ref[:, start:start+64], expected.double()))
        torch.testing.assert_close(actual.double(), ref, atol=1e-4, rtol=1e-6)
        drift = pw._drift(torch.tensor([3., 3.]), torch.tensor([3., 4.]))
        self.assertEqual(drift, dict(max_abs=1., max_abs_ref=4., l2_relative=.2, finite=True, n_changed=1))
        with self.assertRaises(AssertionError):
            pw._drift(torch.tensor([torch.inf]), torch.zeros(1))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = mr.HEADS
        self.qkv = nn.Linear(mr.WIDTH, mr.WIDTH*3)
        self.proj = nn.Linear(mr.WIDTH, mr.WIDTH)

    def forward(self, *args, **kwargs):
        raise RuntimeError("bare synthetic attention")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()

    def forward(self, x, cu):
        return self.attn(x, cu_seqlens=cu, position_embeddings=(1., 0.))


class Vision(nn.Module):
    patch_size, spatial_merge_size, spatial_merge_unit, window_size = 14, 2, 4, 112
    fullatt_block_indexes = mr.GLOBAL_BLOCKS

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block() for _ in range(32)])
        self.fail = None

    def forward(self, hidden_states, grid_thw):
        x = hidden_states[:, :mr.WIDTH]
        local = torch.arange(0, 257, 64, dtype=torch.int32)
        full = torch.tensor([0, 256], dtype=torch.int32)
        if self.fail == "bounds":
            local[1] -= 1
        for i, block in enumerate(self.blocks):
            if i == 1:
                if self.fail == "clone":
                    local = local.clone()
                if self.fail == "mutate":
                    local[1] = 63
                if self.fail == "extra":
                    a = x[None]
                    F.scaled_dot_product_attention(a, a, a)
                if self.fail == "abort":
                    raise RuntimeError("stopped")
            x = x + .05*block(x, full if i in self.fullatt_block_indexes else local)
        return x[::4, :1].expand(-1, 3584)


def _fake():
    return (SimpleNamespace(Qwen2_5_VisionTransformerPretrainedModel=Vision,
                            Qwen2_5_VLVisionBlock=Block,
                            Qwen2_5_VLVisionSdpaAttention=Attention,
                            apply_rotary_pos_emb_vision=lambda q, k, cos, sin: (q, k)),
            Attention.forward)


def _hooks(vi):
    return [(id(m), tuple(m._forward_pre_hooks), tuple(m._forward_hooks), vars(m).get("forward"))
            for m in vi.modules()]


class Tower(unittest.TestCase):
    def setUp(self):
        # Keep whole windows and all 32 blocks. Only width, grid and dtype shrink.
        for p in (patch.multiple(mr, _source=_fake, WIDTH=8, HEADS=2, EDGES=(224,), DTYPE=torch.float32),
                  patch.object(pw, "EDGE", 224)):
            p.start()
            self.addCleanup(p.stop)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(138)
            self.host = SimpleNamespace(vi=Vision().eval(), device=torch.device("cpu"))
            self.x = torch.randn(256, 1176)
        self.vi = self.host.vi
        self.grid = torch.tensor([[1,16,16]])
        self.before = _hooks(self.vi)

    def clean(self):
        self.assertEqual(_hooks(self.vi), self.before)
        self.assertFalse(hasattr(self.vi, mr._SCOPE))

    @torch.inference_mode()
    def test_dense_replay_and_receipt(self):
        self.assertEqual(pw.preflight(self.host), mr.preflight(self.host))
        with mr.mask_mode(self.host, "reuse"):
            reference = self.vi(self.x, self.grid)
        self.clean()
        with pw.packed_mode(self.host, audit=True) as r:
            actual = self.vi(hidden_states=self.x, grid_thw=self.grid)
            self.assertEqual(r, {})
        self.clean()
        torch.testing.assert_close(actual, reference, rtol=1.e-5, atol=1.e-5)
        self.assertTrue(pw.check_receipt(json.loads(json.dumps(r, allow_nan=False)), True))
        self.assertEqual([d["layer"] for d in r["drift"] if d["dense_fp64"]], [0, 30])
        for d in r["drift"]:
            self.assertEqual(d["packed_shape"], [8,64,4])
            self.assertLess(d["max_abs"], 1.e-4)
            if d["packed_fp64"] is not None:
                self.assertLess(d["packed_fp64"]["max_abs"], 1.e-4)
                self.assertLess(d["dense_fp64"]["max_abs"], 1.e-4)
        for field, value in (("layer", 1), ("packed_shape", [2,256,4]), ("n_changed", 2049),
                             ("finite", False), ("packed_fp64", None), ("max_abs", float("nan"))):
            bad = deepcopy(r)
            bad["drift"][0][field] = value
            with self.assertRaises(AssertionError):
                pw.check_receipt(bad, True)
        with self.assertRaises(AssertionError):
            pw.check_receipt(dict(r, dense_local_sha=r["mask_sha"]["global"]), True)
        with self.assertRaises(AssertionError):
            pw.check_receipt(r)

    @torch.inference_mode()
    def test_per_request_masks_and_no_diagnostics(self):
        snapshots = []
        original = pw._Request.end
        def witness(req, *args):
            snapshots.append(dict(req.masks))
            return original(req, *args)
        with (patch.object(pw._Request, "end", witness),
              patch.object(mr, "_oracle", side_effect=AssertionError),
              patch.object(pw._Request, "_audit_local", side_effect=AssertionError)):
            for _ in range(2):
                with pw.packed_mode(self.host) as receipt:
                    self.vi(self.x, self.grid)
                self.clean()
                self.assertTrue(pw.check_receipt(receipt))
                self.assertNotIn("drift", receipt)
                self.assertEqual(receipt["mask_bytes_built"], 256**2+64**2)
        self.assertEqual(len(snapshots), 2)
        for kind in ("global", "local"):
            self.assertIsNot(snapshots[0][kind], snapshots[1][kind])

    @torch.inference_mode()
    def test_wrong_window_and_head_order_rejected(self):
        for name, fn in (("_pack", pw._pack), ("_restore", pw._restore)):
            with patch.object(pw, name, lambda x: fn(x).roll(1, 0)), self.assertRaises(AssertionError):
                with pw.packed_mode(self.host, audit=True):
                    self.vi(self.x, self.grid)
            self.clean()
        original = mr._build
        def corrupt(cu, device):
            mask = original(cu, device)
            mask[0, 0, 64] = True
            return mask
        with patch.object(mr, "_build", corrupt), self.assertRaises(AssertionError):
            with pw.packed_mode(self.host, audit=True):
                self.vi(self.x, self.grid)
        self.clean()
        for failure in ("bounds", "clone", "mutate", "extra"):
            self.vi.fail = failure
            with self.assertRaises(AssertionError):
                with pw.packed_mode(self.host, audit=True):
                    self.vi(self.x, self.grid)
            self.clean()

    @torch.inference_mode()
    def test_exit_and_rollback(self):
        with self.assertRaises(AssertionError):
            with pw.packed_mode(self.host):
                pass
        self.clean()
        for first, second in ((pw.packed_mode(self.host), mr.mask_mode(self.host, "reuse")),
                              (mr.mask_mode(self.host, "reuse"), pw.packed_mode(self.host))):
            with self.assertRaises(RuntimeError):
                with first, second:
                    pass
            self.clean()
        self.vi.fail = "abort"
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            with pw.packed_mode(self.host, audit=True) as r:
                self.vi(self.x, self.grid)
        self.assertEqual(r, {})
        self.clean()
        with self.assertRaisesRegex(RuntimeError, "bare"):
            self.vi(self.x, self.grid)
        self.vi.fail = None
        with self.assertRaises(AssertionError):
            with pw.packed_mode(self.host):
                self.vi(self.x, self.grid)
                self.vi(self.x, self.grid)
        self.clean()


if __name__ == "__main__":
    unittest.main()
