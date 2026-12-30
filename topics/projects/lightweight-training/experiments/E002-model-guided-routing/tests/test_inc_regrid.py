"""CPU checks for Z2. No model, weights, image processor or GPU is used."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

from e002 import inc_regrid as worker, inc_regrid_vision as vision, inc_cascade, inc_context
from e002.runlog import tensor_digest


class Projection(nn.Module):
    def forward(self, px):
        return px[:, :1].expand(-1, 1280).contiguous()


class Pass(nn.Module):
    def forward(self, x, **kwargs):
        return x


class Merger(nn.Module):
    def forward(self, x):
        return x[:, 0].reshape(-1, 4).repeat(1, 896)


class Layout(nn.Module):
    # Use the pinned library's *layout functions* on a parameter-free fixture.
    forward = Qwen2_5_VisionTransformerPretrainedModel.forward
    get_window_index = Qwen2_5_VisionTransformerPretrainedModel.get_window_index
    rot_pos_emb = Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb
    fullatt_block_indexes = [7, 15, 23, 31]
    spatial_merge_size, spatial_merge_unit, patch_size, window_size = 2, 4, 14, 112

    def __init__(self):
        super().__init__()
        self.patch_embed = Projection()
        self.blocks = nn.ModuleList([Pass() for _ in range(32)])
        self.merger = Merger()

    def rotary_pos_emb(self, n):
        return torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([1., .125])


def pixels():
    return (torch.arange(2304).remainder(199).bfloat16()[:, None].expand(-1, 1176),
            torch.tensor([[1, 48, 48]]))


def features(side, seed):
    rng = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(side * side, *shape, generator=rng).bfloat16()
    return dict(h16=rand(4, 9), h24=rand(4, 9), z=rand(15))


class Regrid(unittest.TestCase):
    def test_native_layout_and_inverse(self):
        vi = Layout()
        px, grid = pixels()
        actual, proof = vision.encode(vi, (px, grid))
        orig = px[:, 0].reshape(576, 4)
        mean = orig.float().mean(1).bfloat16()
        expected = {"a": orig, "b": mean[:, None].expand(-1, 4),
                    "c": torch.stack([mean.view(24, 24)[dy::2, dx::2].flatten()
                                      for dy in (0, 1) for dx in (0, 1)], 1)}
        for mode, rows in expected.items():
            for k in ("h16", "h24"):
                self.assertTrue(torch.equal(rows, actual[mode][k][:, :, 0]))
            self.assertTrue(torch.equal(rows, actual[mode]["z"][:, :4]))
            info = proof["modes"][mode]
            self.assertEqual(info["patch"], 2304)
            self.assertEqual(info["blocks"], [rows.numel()] * 32)
            self.assertEqual(info["merger"], rows.numel())
            h = info["hashes"]
            self.assertEqual(h["recovered"], h["patch" if mode == "a" else "mean"])
        self.assertAlmostEqual(proof["dose"]["relative_l2"],
                               float((orig.float() - mean.float()[:, None]).norm() / orig.float().norm()), places=5)
        self.assertTrue(torch.equal(vi(px, grid), actual["a"]["z"]))

    def test_corrupt_copy_and_swapped_phase_rejected(self):
        vi = Layout()
        _, xy = vision.coordinates(24, "cpu")
        x = torch.zeros(2304, 8, dtype=torch.bfloat16)
        x[3, 0] = -0.
        with self.assertRaises(AssertionError):
            vision.recover(x, xy, "b")
        original = vi.rot_pos_emb
        vi.rot_pos_emb = lambda grid: original(grid).flip(0)
        with self.assertRaises(AssertionError):
            vision.encode(vi, pixels())
        self.assertTrue(all(not m._forward_hooks for m in vi.modules()))

    def test_fp32_and_rounded_means(self):
        # A large cancellation makes intermediate BF16 sums lose the +1 terms.
        x = torch.tensor([1024, 1, -1024, 1], dtype=torch.bfloat16).repeat(576).reshape(-1, 1)
        for mode in ("b", "c"):
            result, mean = vision.regrid(x, mode)
            self.assertTrue(bool((result == .5).all() and (mean == .5).all()))
        with self.assertRaises(AssertionError):
            vision.regrid(x.float(), "c")

    def test_native_route_identity(self):
        q, r = features(24, 9), features(24, 10)
        inputs, proof = worker.route(q, r, "a")
        dev = {}
        for k in (16, 24):
            arrays, geometry = inc_cascade.measure(q[f"h{k}"], r[f"h{k}"], k)
            for tag in worker.TAGS:
                self.assertEqual(proof["layers"][str(k)][tag], tensor_digest(arrays[tag]))
            for tag, value in geometry.items():
                self.assertEqual(proof["geometry"][tag], value)
            dev[worker.TAPS.index(k)] = arrays["dev"]
        native = inc_context.route("core12.pool", dict(z=q["z"], dev=dev), r["z"], None)
        self.assertEqual(worker.identity(native), worker.identity(inputs))

    def test_compact_pool_anchor_and_vote(self):
        q, r = features(12, 21), features(12, 22)
        (pool, ri, rows, vi, _), proof = worker.route(q, r, "c")
        for j, anchor in enumerate(ri.tolist()):
            y, x = divmod(j, 4)
            self.assertEqual(anchor, y * 144 + x * 6)
            source = r["z"].reshape(12, 12, -1)[3*y:3*y+3, 3*x:3*x+3]
            self.assertTrue(torch.equal(pool[j], source.float().mean((0, 1)).bfloat16()))
        self.assertEqual(vi.tolist(), [48*(i//12) + 2*(i%12) for i in proof["selected"]])
        self.assertTrue(torch.equal(rows, q["z"][proof["selected"]]))
        self.assertEqual(len(vi), 12)
        values = torch.zeros(144)
        values[[78, 6, 72, 0]] = 1
        self.assertEqual(worker.summarize(values, 12),
                         dict(score=1., cells=[0, 6, 72, 78], quadrant="upper-left"))

    def test_replay_only_first_but_pack_all(self):
        lm = Mock(prefix="prefix")
        lm.ids_for.return_value = torch.tensor([[1, 2]])
        q = dict(prefix="prefix", body="body", question_id="qid")
        example = dict(answer=dict(decode_ok=True, steps=2))
        for first in (False, True):
            store, ledger = Mock(), Mock()
            modes = {m: dict(questions={}, cells=[], anchors=[], rows=[]) for m in worker.MODES}
            with patch.object(worker, "assemble", return_value=SimpleNamespace(pos=torch.zeros(3, 1, 2))) as pack, \
                    patch.object(worker, "answer_record", side_effect=lambda *args: dict(example)) as generate:
                worker.read_out(SimpleNamespace(lm=lm, device="cpu"), q, "R2", modes, modes,
                                first, "fingerprint", store, ledger)
            self.assertEqual(pack.call_count, 3)
            self.assertEqual(generate.call_count, 2 + int(first))
            self.assertEqual([c.args[0][1] for c in store.put.call_args_list], list("abc" if first else "bc"))
            self.assertTrue(all("qid" in info["questions"] for info in modes.values()))
