"""Frozen Qwen2.5-VL-7B BF16 SDPA host with native-resolution input.

The language readout is the E006 path (shared/engine.py with the sealed SDPA patch):
original rows and original M-RoPE positions of the kept cells, the complete prefill,
lm_head over the normalised prefill and the FP32 log-softmax at the first answer position.
Only the preparation of the image differs: the processor aligns the original image to
28-pixel multiples (optionally capped by ``max_pixels``) instead of a bicubic 672 x 672 resize.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import ANSWER, IMAGE_TOKEN, MODEL, REV, SRC, TAPS, log
from .features import tensor_hash, window_cells

sys.path.append(str(SRC))


def import_qwen():
    import s2prune.qwen as q
    assert Path(q.__file__).resolve().parent == (SRC / "s2prune").resolve(), "wrong s2prune import"
    return q


def keep_positions(input_ids, model, idx):
    """Text positions in order, then the surviving image placeholders in original order."""
    full = input_ids[0]
    visual = full == model.config.image_token_id
    vpos = torch.nonzero(visual).flatten()
    other = torch.nonzero(~visual).flatten()
    if idx is None:
        return torch.arange(len(full), device=full.device)
    assert len(idx) == len(torch.unique(idx)) and 0 <= int(idx.min()) <= int(idx.max()) < len(vpos)
    surviving = vpos.index_select(0, idx)
    keep = torch.cat((other, surviving)).sort().values
    assert torch.equal(keep[visual[keep]], surviving) and torch.equal(keep[~visual[keep]], other)
    return keep


def masked_forward(q, lm, h, pos, mask, cache, start, end):
    if start == end:
        return h
    rot = lm.rotary_emb(h, pos)
    masks = q._make_mask(lm, h, mask)
    physical = torch.arange(h.shape[1], device=h.device)
    for i in range(start, end):
        out = lm.layers[i](
            h,
            attention_mask=q._layer_attention_mask(lm, masks, i),
            position_embeddings=rot,
            position_ids=None,
            past_key_value=cache,
            use_cache=True,
            cache_position=physical,
            output_attentions=False,
        )
        h = out[0]
    return h


class Engine:
    def __init__(self):
        q = import_qwen()
        self.q = q
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        self.model, self.processor, self.tok = q.load_model(str(MODEL), attention_implementation="sdpa")
        self.lm = self.model.model
        self.layers = len(self.lm.layers)
        self.device = self.model.device
        self.vi = self.model.visual
        model = self.model
        tokens = []
        for word in ("Yes", "No"):
            ids = self.tok.encode(word, add_special_tokens=False)
            assert len(ids) == 1
            tokens.extend(ids)
        assert tuple(tokens) == ANSWER, tokens
        assert self.layers == 28 and len(self.vi.blocks) == 32, "unrecognised Qwen2.5-VL-7B"
        assert not model.training and model.dtype == torch.bfloat16
        assert model.config._attn_implementation == "sdpa"
        assert all(type(b.attn).__name__ == "Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__ == "Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        assert int(model.config.image_token_id) == IMAGE_TOKEN
        self.color = tuple(int(x * 255) for x in self.processor.image_processor.image_mean)
        self._order = {}
        self.factor = int(self.processor.image_processor.merge_size * self.processor.image_processor.patch_size)
        # The library's vision attention passes 3-D q, k, v and a [1, seq, seq] boolean mask, so
        # SDPA always takes its unfused (math) kernel. Keep that call untouched: at native
        # resolution any other chunking or kernel changes the tower output far beyond rounding.
        self.attention = "library-sdpa-math"
        self.backend = dict(lm="sdpa", vision=type(self.vi.blocks[0].attn).__name__,
                            vision_call=self.attention, lm_attention=type(self.lm.layers[0].self_attn).__name__,
                            tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                            cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
        log("model", REV, self.layers, self.device, self.color, self.backend)

    def raster_order(self, height, width):
        """Permutation from the vision-tower cell sequence to raster order, checked by construction."""
        key = (height, width)
        if key not in self._order:
            index, _ = self.vi.get_window_index(torch.tensor([[1, height * 2, width * 2]]))
            expected = window_cells(height, width, self.vi.window_size // self.factor)
            assert index.tolist() == expected, "window permutation"
            self._order[key] = index.argsort().to(self.device)
        return self._order[key]

    @torch.inference_mode()
    def prepare(self, sample, image, *, resize=None, max_pixels=None, min_pixels=None, verify=False):
        """Run the vision tower once and return everything the selectors and the readout need."""
        model, processor = self.model, self.processor
        ip = processor.image_processor
        saved = (ip.min_pixels, ip.max_pixels)
        if max_pixels is not None:
            ip.max_pixels = int(max_pixels)
        if min_pixels is not None:
            ip.min_pixels = int(min_pixels)
        try:
            im = image.resize(resize, Image.Resampling.BICUBIC) if resize else image
            text = processor.apply_chat_template(
                [dict(role="user", content=[dict(type="image", image=im),
                                             dict(type="text", text=sample["prompt"])])],
                tokenize=False, add_generation_prompt=True,
            )
            buffers = []
            handles = [self.vi.register_forward_pre_hook(lambda m, a: buffers.append(a[0]))]
            taps = (*TAPS, 32) if verify else TAPS
            blocks = {}
            for n in taps:
                def get(module, args, output, n=n):
                    blocks[n] = output
                handles.append(self.vi.blocks[n - 1].register_forward_hook(get))
            try:
                out = processor(text=[text], images=[im], return_tensors="pt")
                input_ids = out["input_ids"].to(self.device)
                attention_mask = out["attention_mask"].to(self.device)
                grid = out["image_grid_thw"].to(self.device)
                position_ids = self.q._build_position_ids(model, out, input_ids, attention_mask, grid)
                dtype = self.vi.get_dtype() if hasattr(self.vi, "get_dtype") else next(self.vi.parameters()).dtype
                visual = self.vi(out["pixel_values"].to(device=self.device, dtype=dtype), grid).reshape(-1, model.config.hidden_size)
            finally:
                for handle in handles:
                    handle.remove()
            t, ph, pw = [int(v) for v in grid[0].tolist()]
            assert t == 1 and ph % 2 == 0 and pw % 2 == 0, "single image with an even patch grid"
            height, width = ph // 2, pw // 2
            cells = height * width
            positions = torch.nonzero(input_ids[0] == model.config.image_token_id).flatten()
            assert len(positions) == cells and int(torch.diff(positions).max()) == 1, "image placeholders"
            embeds = model.get_input_embeddings()(input_ids)
            embeds[0, positions] = visual.to(embeds)
            inv = self.raster_order(height, width)
            if verify:
                remerges = self.vi.merger(blocks[32]).index_select(0, inv)
                assert torch.equal(remerges, visual), "block 32 does not remerge the visual tokens"
            order = {n: blocks[n].reshape(cells, 4, -1).index_select(0, inv).reshape(4 * cells, -1) for n in TAPS}
            assert visual.dtype == torch.bfloat16 and order[TAPS[0]].dtype == torch.bfloat16
            mapping = dict(
                grid=[t, ph, pw], cells=[height, width], n=cells, text=int(len(input_ids[0]) - cells),
                input_ids=input_ids[0].tolist(), input_hash=tensor_hash(buffers[0]),
                visual_hash=tensor_hash(visual), position_hash=tensor_hash(position_ids),
                canvas=[im.size[0], im.size[1]],
            )
        finally:
            ip.min_pixels, ip.max_pixels = saved
        return dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    input_embeds=embeds, visual_tokens=visual, blocks=order, mapping=mapping)

    @torch.inference_mode()
    def readout(self, prep, idx=None):
        """One language answer. ``idx``: kept raster cells in ascending order; None keeps every cell."""
        model, lm = self.model, self.lm
        keep = keep_positions(prep["input_ids"], model, idx)
        h = prep["input_embeds"].index_select(1, keep)
        mask = prep["attention_mask"].index_select(1, keep)
        pos = prep["position_ids"].index_select(2, keep)
        cache = self.q._new_dynamic_cache(lm.config)
        h = masked_forward(self.q, lm, h, pos, mask, cache, 0, self.layers)
        first = model.lm_head(lm.norm(h))[0, -1]
        assert torch.isfinite(first).all()
        lp = torch.log_softmax(first.float(), dim=-1)
        yes, no = [float(lp[i]) for i in ANSWER]
        return dict(yes=yes, no=no, s=yes - no, argmax=int(first.argmax()), length=int(keep.numel()),
                    position_hash=tensor_hash(pos))
