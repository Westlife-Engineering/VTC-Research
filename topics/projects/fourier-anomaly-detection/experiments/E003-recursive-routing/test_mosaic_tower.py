"""R97 CPU fixtures only. No checkpoint, sample, CUDA, or download."""
from types import MethodType, SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

import mosaic_tower as mt


def mask(n):
    result = np.zeros((12, 12), np.bool_)
    result.flat[np.random.default_rng(97).permutation(144)[:n]] = True
    return result


def oracle(m, corner):
    out = []
    for y, x in np.ndindex(m.shape):
        for j in (range(4) if m[y, x] else [corner]):
            cy, cx = 2*y+j//2, 2*x+j%2
            pos = 24*cy+cx
            source = pos if m[y, x] else 576+12*y+x
            out.append((pos, source, 6*(cy//4)+cx//4))
    return sorted(out)


class Packing(unittest.TestCase):
    def test_all_sizes_and_origins(self):
        for n in (0, 1, 8, 16, 32, 143, 144):
            m = mask(n).T
            for corner in range(4):
                plan = mt.layout(torch.from_numpy(m), corner)
                rows = oracle(m, corner)
                self.assertEqual(plan.keep.tolist(), [i for i, _, _ in rows])
                self.assertEqual(plan.source.tolist(), [i for _, i, _ in rows])
                self.assertEqual(len(set(plan.keep)), 144+3*n)
                self.assertEqual(len(set(plan.source)), 144+3*n)
                traversal = sorted(range(len(rows)), key=lambda i: rows[i][2])
                self.assertEqual(plan.window.tolist(), traversal)
                windows = [4*sum(w == j for _, _, w in rows) for j in range(36)]
                self.assertEqual(np.diff(plan.cu).tolist(), windows)
                self.assertEqual(plan.cu.dtype, np.int32)
                self.assertEqual(plan.cu[0], 0)
                self.assertEqual(plan.cu[-1], len(rows)*4)
                self.assertTrue(set(windows) <= {16, 28, 40, 52, 64})

    def test_complete_patch_groups(self):
        encoded = torch.arange(2880, dtype=torch.float32)[:, None].expand(-1, mt.WIDTH).contiguous()
        large, small = encoded.split([2304, 576])
        for n in (0, 16, 144):
            m = mask(n)
            for corner in (0, 3):
                result = mt.pack(large, small, mt.layout(m, corner))
                indices = [4*i+j for _, i, _ in oracle(m, corner) for j in range(4)]
                self.assertEqual(len(result), 4*(144+3*n))
                self.assertTrue(result.is_contiguous())
                self.assertTrue(torch.equal(result, encoded[indices]))

    def test_views_and_rejection(self):
        im = Image.fromarray(np.random.default_rng(1).integers(0, 256, (310, 751, 3), np.uint8))
        pair = mt.views(im)
        self.assertIs(mt.views(pair), pair)
        for x, n in zip(pair, (672, 336), strict=True):
            self.assertEqual(x.tobytes(), im.resize((n, n), Image.Resampling.BICUBIC).tobytes())
        for pair in (pair[::-1], (pair[0], pair[1].convert("L")), (im,)):
            with self.assertRaises(ValueError):
                mt.views(pair)
        for bad in (np.zeros((12, 12)), mask(2).ravel(), torch.zeros(12, 12), [True]):
            with self.assertRaises(ValueError):
                mt.layout(bad)
        for index in (-1, 4, True, 0.5):
            with self.assertRaises((TypeError, ValueError)):
                mt.layout(mask(1), index)
        with self.assertRaises(ValueError):
            mt.pack(torch.zeros(2304, mt.WIDTH), None, mt.layout(mask(16)))


def mini():
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
    cfg = Qwen2_5_VLVisionConfig(depth=2, hidden_size=8, intermediate_size=16, num_heads=1,
                                 out_hidden_size=8, fullatt_block_indexes=[1])
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(97)
        return Qwen2_5_VisionTransformerPretrainedModel(cfg).eval()


class Vision(unittest.TestCase):
    @torch.inference_mode()
    def test_real_hf_blocks_all_fine_and_partial(self):
        vi, grid = mini(), torch.tensor(mt.GRID)
        self.assertEqual(type(vi.blocks[0].attn).__name__, "Qwen2_5_VLVisionSdpaAttention")
        rng = torch.Generator(device="cpu").manual_seed(97)
        pixels = torch.randn(2304, mt.WIDTH, generator=rng)
        actual, info = mt.tower(vi, pixels, grid, mt.layout(mask(144)), check=True)
        expected = vi(pixels, grid)
        self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)))
        self.assertEqual(info["window_lengths"], [64]*36)
        self.assertEqual(info["block_rows"], [2304, 2304])

        # Scatter the independent embedding into rectangular slots, then filter HF windows.
        # Small inputs can cause different floating-point rounding in Conv3D,
        # so the exact reference uses a separately packed Conv3D of the same shape.
        fine = mask(16)
        plan = mt.layout(fine, 3)
        low = torch.randn(576, mt.WIDTH, generator=rng)
        packed = mt.pack(pixels, low, plan)
        answer, info = mt.tower(vi, packed, grid, plan, check=True)
        self.assertEqual(info["patch_rows"], 768)
        self.assertEqual(info["global_blocks"], [1])
        self.assertEqual(info["block_rows"], [768]*2)
        self.assertEqual(info["merger_rows"], 192)
        placed = oracle(fine, 3)
        seq = torch.tensor([p for p, _, _ in placed])
        source = torch.tensor([s for _, s, _ in placed])
        input_rows = torch.cat([pixels, low]).view(720, 4, -1)[source].reshape(768, -1)
        self.assertTrue(torch.equal(input_rows, packed))
        index, _ = vi.get_window_index(grid)
        window_seq = index[torch.isin(index, seq)]
        self.assertEqual(len(window_seq), 192)
        dense = torch.zeros(576, 4, 8)
        dense[seq] = vi.patch_embed(input_rows).view(192, 4, 8)
        x = dense[window_seq].reshape(768, 8)
        theta = vi.rot_pos_emb(grid).reshape(576, 4, -1)[window_seq].reshape(768, -1)
        theta = torch.cat([theta, theta], dim=1)
        local = [4*sum(w < i for _, _, w in placed) for i in range(37)]
        for block, lens in zip(vi.blocks, (local, [0, 768]), strict=True):
            x = block(x, cu_seqlens=torch.tensor(lens, dtype=torch.int32),
                      position_embeddings=(theta.cos(), theta.sin()))
        expected = vi.merger(x)[window_seq.argsort()]
        self.assertTrue(torch.equal(answer, expected))


class Stamp(nn.Module):
    def forward(self, x):
        return x[:, :8].contiguous()


class Reader(nn.Module):
    def forward(self, x):
        return x.reshape(-1, 4, 8)[:, 0, :1].expand(-1, 3584).contiguous()


class Probe(nn.Module):
    def forward(self, x, *, cu_seqlens, position_embeddings):
        self.seen = len(x), cu_seqlens.tolist(), len(position_embeddings[0])
        return x


class Processor:
    def __init__(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        self.image_processor = Qwen2VLImageProcessor()

    def apply_chat_template(self, turns, **kwargs):
        return turns[0]["content"][1]["text"]

    def __call__(self, text, images, return_tensors):
        b = self.image_processor(images=images, return_tensors=return_tensors)
        ids = torch.ones((1, 613), dtype=torch.long)
        ids[0, 10:586] = 3
        b.update(input_ids=ids, attention_mask=torch.ones_like(ids))
        return b


def position(model, b, ids, mask, grid):
    return torch.arange(3*613).reshape(3, 1, 613)


def host_fixture():
    from ivt.model import Host
    vi = mini()
    vi.patch_embed, vi.merger = Stamp(), Reader()
    vi.blocks = nn.ModuleList([Probe() for _ in range(32)])
    vi.fullatt_block_indexes = [7, 15, 23, 31]
    model = SimpleNamespace(get_input_embeddings=lambda: lambda ids: torch.ones(
        1, 613, 3584, dtype=torch.bfloat16))
    h = SimpleNamespace(vi=vi.eval(), processor=Processor(), device=torch.device("cpu"), model=model,
                        q=SimpleNamespace(_build_position_ids=position), vtoken=3)
    h.compact = MethodType(Host.compact, h)
    h.prepare = MethodType(Host.prepare, h)
    return h


class Prompt(unittest.TestCase):
    @torch.inference_mode()
    def test_prompt_parent_and_live_slots(self):
        from ivt.spec import PROMPT
        h = host_fixture()
        rgb = Image.fromarray(np.random.default_rng(5).integers(0, 256, (385, 529, 3), np.uint8))
        full = h.prepare(rgb, PROMPT, check=True)
        p, keep, _ = mt.prepare(h, rgb, mask(144), check=True)
        mt.assert_full(p, full)
        self.assertEqual(keep.tolist(), list(range(576)))
        images = mt.views(rgb)
        for corner in (0, 3):
            p, keep, info = mt.prepare(h, images, mask(16), corner=corner, check=True)
            self.assertEqual(len(keep), 192)
            self.assertEqual(info["corner"], corner)
            self.assertEqual(info["block_rows"], [768]*32)
            local = np.cumsum([0, *info["window_lengths"]]).tolist()
            for i, layer in enumerate(h.vi.blocks):
                self.assertEqual(layer.seen, (768, [0, 768] if i in (7, 15, 23, 31) else local, 768))
            live = torch.zeros(576, dtype=torch.bool)
            live[keep] = True
            self.assertEqual(torch.count_nonzero(p.query[~live]).item(), 0)
            x, attention, pos = h.compact(p, keep, True)
            other = torch.nonzero(full.inputs[0] != h.vtoken).flatten()
            original = torch.cat([other, full.qpos[keep]]).sort().values
            self.assertEqual(x.shape, (1, 229, 3584))
            self.assertTrue(torch.equal(attention, full.mask[:, original]))
            self.assertTrue(torch.equal(pos, full.pos[:, :, original]))
            self.assertEqual(mt._sha(x[0, 10:-27]), info["audit"]["active_sha"])
            with self.assertRaises(AssertionError):
                mt.assert_full(p, full)


if __name__ == "__main__":
    unittest.main()
