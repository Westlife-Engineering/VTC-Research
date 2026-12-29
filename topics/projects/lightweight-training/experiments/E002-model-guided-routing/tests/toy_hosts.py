"""CPU stand-ins for the two model hosts, used only by the pipeline test.

A 28-layer toy Qwen2.5-VL (hidden size 32, random weights) with a real 32-block vision tower sits behind the
production `LM` core, so packing, edge blocks, attention taps and gradients run through the real code with
meaningless numbers. The AD-Copilot stand-in adds 100 comparison rows per image from a fixed linear read-out.
"""
from __future__ import annotations

import torch
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from e002.config import NO, QWEN_DIR, YES, load_pilot
from e002.lm import LM
from e002.vision import TAPS

CELLS, CMP, HIDDEN, WIDTH = 576, 100, 16, 32
GRID = [1, 48, 48]
CAP = 2  # generated tokens per answer: a random model never stops, and the limit is irrelevant to what is tested
BF = torch.bfloat16


def toy_model():
    vision = dict(depth=32, hidden_size=HIDDEN, intermediate_size=32, num_heads=2, out_hidden_size=WIDTH, in_channels=3,
                  patch_size=14, spatial_merge_size=2, temporal_patch_size=2, fullatt_block_indexes=[7, 15, 23, 31],
                  num_position_embeddings=2304)
    config = Qwen2_5_VLConfig(
        vision_config=vision, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=28, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=151936, image_token_id=151655, video_token_id=151656,
        vision_start_token_id=151652, vision_end_token_id=151653, max_position_embeddings=4096,
        rope_scaling=dict(type="mrope", mrope_section=[1, 1, 2]))  # sums to half of head_dim
    torch.manual_seed(0)
    return Qwen2_5_VLForConditionalGeneration(config).to(BF).eval().requires_grad_(False)


class Proxy:
    """The model as the runner sees it: every attribute of the toy model, plus the library's `generate`."""

    def __init__(self, model, generate):
        self._model, self.generate = model, generate

    def __getattr__(self, name):
        return getattr(self._model, name)


class ToyHost:
    """Stand-in for `QwenHost`: same public methods, no CUDA, no checkpoint assertions."""
    per_image = CELLS

    def __init__(self):
        self.model = toy_model()
        self.proc = AutoProcessor.from_pretrained(QWEN_DIR, local_files_only=True, use_fast=False)
        self.lm = LM(self.model, self.proc.tokenizer, load_pilot()["qa"]["prefix"])
        answer = self.lm.answer
        self.lm.answer = lambda packed, limit, block=None, candidates=(): answer(packed, min(limit, CAP), block=block, candidates=candidates)
        self.device = torch.device("cpu")
        self.vi = self.model.visual
        self.inverse = self.vi.get_window_index(torch.tensor([GRID]))[0].argsort()

    def grid(self, n: int) -> torch.Tensor:
        return torch.tensor([GRID] * n)

    @torch.no_grad()
    def features(self, pixel_values, grid_thw, taps=TAPS):
        """Merger rows and block outputs of the toy tower in raster order."""
        n, taps = len(grid_thw), tuple(taps)
        found = {}
        handles = [self.vi.blocks[k - 1].register_forward_hook(lambda module, args, out, k=k: found.__setitem__(k, out))
                   for k in taps]
        try:
            z = self.vi(pixel_values.to(BF), grid_thw=grid_thw)
        finally:
            for handle in handles:
                handle.remove()
        inverse = self.inverse.repeat(n) + torch.arange(n).repeat_interleave(CELLS) * CELLS
        feats = {f"h{k}": found[k].reshape(n * CELLS, 4, HIDDEN).index_select(0, inverse) for k in taps}
        feats["z"] = z
        return feats

    def stock_inputs(self, ref_rgb, qry_rgb, prompt: str) -> dict:
        text = self.lm.template(prompt)
        batch = self.proc(text=[text], images=[ref_rgb, qry_rgb], return_tensors="pt")
        return dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"].to(BF), image_grid_thw=batch["image_grid_thw"])

    @torch.no_grad()
    def stock_first_logits(self, batch, sequence: bool = False):
        hidden = self.model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1:]
        return self.model.lm_head(hidden)[0, 0]


class ToyAD(ToyHost):
    """Stand-in for `ADHost`: 576 raw rows plus 100 comparison rows per image, compared with itself and the previous image."""
    per_image = CELLS + CMP

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.readout = torch.nn.Linear(HIDDEN, WIDTH).to(BF).eval().requires_grad_(False)
        self.queries = (torch.randn(CMP, HIDDEN) * 0.5).to(BF)
        self.last = None
        stock = self.lm.positions

        def positions(input_ids, image_grid_thw):
            """Stock positions of the raw rows; every comparison row follows the last raw row on the diagonal."""
            blocks = self.lm.layout(input_ids)
            keep = torch.ones(input_ids.shape[1], dtype=torch.bool)
            for start, end in blocks:
                keep[start + CELLS:end] = False
            pos = stock(input_ids[:, keep], image_grid_thw)
            out, source = [], 0
            for index, (start, end) in enumerate(blocks):
                before = start - index * CMP  # where this image begins once the comparison tokens are removed
                out.append(pos[:, :, source:before])
                out.append(pos[:, :, before:before + CELLS])
                t, h = int(pos[0, 0, before + CELLS - 1]), int(pos[1, 0, before + CELLS - 1])
                diagonal = torch.arange(CMP) + h + 1
                out.append(torch.stack([torch.full((CMP,), t), diagonal, diagonal])[:, None])
                source = before + CELLS
            out.append(pos[:, :, source:])
            return torch.cat(out, 2)

        self.lm.positions = positions
        self.model = Proxy(self.model, self._generate)

    def _generate(self, **kwargs):
        limit = min(kwargs.get("max_new_tokens", 8), CAP)
        with torch.no_grad():
            answer = self.lm.answer(self.pack_for(kwargs), limit, candidates=(YES, NO))
        return torch.tensor([kwargs["input_ids"][0].tolist() + answer.ids])

    @torch.no_grad()
    def vision(self, pixel_values, n: int, taps=TAPS):
        taps = tuple(taps)
        found, captured = {}, {}
        handles = [self.vi.blocks[k - 1].register_forward_hook(lambda module, args, out, k=k: found.__setitem__(k, out))
                   for k in taps]
        handles.append(self.vi.merger.register_forward_pre_hook(lambda module, args: captured.__setitem__("pre", args[0])))
        try:
            merged = self.vi(pixel_values.to(BF), grid_thw=self.grid(n))
            merged = merged[0] if isinstance(merged, tuple) else merged
        finally:
            for handle in handles:
                handle.remove()
        out = []
        for s in range(n):
            feats = {f"h{k}": found[k].reshape(n * CELLS, 4, HIDDEN)[s * CELLS:(s + 1) * CELLS].index_select(0, self.inverse)
                     for k in taps}
            feats.update(z=merged[s * CELLS:(s + 1) * CELLS], pre=captured["pre"][s * 4 * CELLS:(s + 1) * 4 * CELLS])
            out.append(feats)
        return out, self.compare([feats["pre"] for feats in out])["rows"]

    def compare(self, currents, taps=()):
        """Encoder: each image keeps its own features and adds a tenth of the previous image (the first one: of itself)."""
        batched = torch.stack(currents)
        previous = batched.roll(1, 0)
        if len(currents) > 1:
            previous[0] = previous[1]
        encoded = (batched.float() + 0.1 * previous.float()).to(BF)
        return dict(encoded=encoded, rows=self.aggregate(encoded))

    @torch.no_grad()
    def aggregate(self, encoded, mask=None):
        pooled = encoded.float().mean(1, keepdim=True).to(BF)
        return self.readout(pooled + self.queries[None] * 0.01).view(len(encoded), CMP, WIDTH)

    def self_compare(self, qry_pre):
        return self.compare([qry_pre, qry_pre])

    def pair(self, ref_px, qry_px, taps=TAPS):
        feats, compare = self.vision(torch.cat([ref_px, qry_px]), 2, taps)
        self.last = ((feats[0]["z"], compare[0]), (feats[1]["z"], compare[1]))
        return dict(ref=feats[0], qry=feats[1], cmp_ref=compare[0], cmp_qry=compare[1])

    def pack(self, prompt, ref, qry):
        ids = self.lm.ids_for(self.lm.template(prompt), [self.per_image, self.per_image])
        return self.lm.assemble(ids, self.lm.positions(ids, self.grid(2)), [torch.cat(ref), torch.cat(qry)], prompt=prompt)

    def pack_for(self, batch):
        return self.lm.assemble(batch["input_ids"], self.lm.positions(batch["input_ids"], batch["image_grid_thw"]),
                                [torch.cat(self.last[0]), torch.cat(self.last[1])])

    def stock_inputs(self, prompt, ref_px, qry_px):
        self.pair(ref_px, qry_px)
        ids = self.lm.ids_for(self.lm.template(prompt), [self.per_image, self.per_image])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.cat([ref_px, qry_px]),
                    image_grid_thw=self.grid(2))

    @torch.no_grad()
    def stock_first_logits(self, batch, sequence=False):
        """The stock Qwen path cannot carry 676 tokens per image, so the stand-in rebuilds the packed input."""
        return self.lm.first_logits(self.pack_for(batch))


def install():
    """Point every runner at the stand-ins. The runners import the host classes inside their functions, so the
    source modules are patched and each call picks the stand-in up."""
    import e002.adcopilot
    import e002.qwen
    e002.qwen.QwenHost = ToyHost
    e002.adcopilot.ADHost = ToyAD
    # The runners time and account on CUDA; on CPU those calls are no-ops.
    torch.cuda.synchronize = lambda *args, **kwargs: None
    torch.cuda.max_memory_allocated = lambda *args, **kwargs: 0
    torch.cuda.empty_cache = lambda *args, **kwargs: None
