"""Native Qwen2.5-VL-7B-Instruct: frozen BF16 SDPA host with per-block taps of the vision tower."""
from __future__ import annotations

import json
import re
from functools import reduce

import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.feature_extraction_utils import BatchFeature

from .config import NO, QWEN_DIR, YES, load_pilot
from .lm import LM

TAPS = (7, 8, 15, 16, 23, 24, 31, 32)
CELLS, EDGE, WIDTH, HIDDEN = 576, 672, 3584, 1280
GRID = [1, 48, 48]
LETTERS = list(range(32, 41))


class QwenHost:
    def __init__(self, prefix: str | None = None):
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly one GPU to the host")
        if torch.__version__ != "2.4.1+cu121" or transformers.__version__ != "4.55.4":
            raise ValueError("E002 runs on torch 2.4.1+cu121 with transformers 4.55.4")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        self.proc = AutoProcessor.from_pretrained(QWEN_DIR, local_files_only=True, use_fast=False)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0}).eval().requires_grad_(False)
        self.vi = self.model.visual
        self.lm = LM(self.model, self.proc.tokenizer, prefix or load_pilot()["qa"]["prefix"])
        expected = json.loads((QWEN_DIR / "model.safetensors.index.json").read_text())["weight_map"]
        state = self.model.state_dict()
        # The snapshot predates the language_model/visual layout; apply the library's own key conversion.
        current = {reduce(lambda key, rule: re.sub(rule[0], rule[1], key), self.model._checkpoint_conversion_mapping.items(), name)
                   for name in expected}
        if current != set(state) or len(expected) != 729:
            raise ValueError("loaded tensors differ from the snapshot index")
        if not all(p.dtype == torch.bfloat16 and p.device == self.device and not p.requires_grad
                   for p in self.model.parameters()):
            raise ValueError("every parameter must be frozen BF16 on the device")
        if len(self.vi.blocks) != 32 or list(self.vi.fullatt_block_indexes) != [7, 15, 23, 31] or self.lm.n_layers != 28:
            raise ValueError("unexpected vision or text depth")
        if (self.vi.config._attn_implementation != "sdpa"
                or type(self.vi.blocks[0].attn).__name__ != "Qwen2_5_VLVisionAttention"):
            raise ValueError("vision blocks are not the SDPA attention this host was checked with")
        if self.model.config.image_token_id != 151655 or self.model.config.rope_scaling["mrope_section"] != [16, 24, 24]:
            raise ValueError("unexpected image token or M-RoPE sections")
        encode = lambda text: self.proc.tokenizer.encode(text, add_special_tokens=False)
        if encode("Yes") != [YES] or encode("No") != [NO] or [encode(c)[0] for c in "ABCDEFGHI"] != LETTERS:
            raise ValueError("answer tokens differ from the verified ids")
        order, _ = self.vi.get_window_index(torch.tensor([GRID]))
        if sorted(order.tolist()) != list(range(CELLS)):
            raise ValueError("window order is not a permutation of the cells")
        pair, _ = self.vi.get_window_index(torch.tensor([GRID, GRID]))
        if pair.tolist() != (order.tolist() + (order + CELLS).tolist()):
            raise ValueError("two images are not windowed one after the other")
        self.inverse = order.argsort().to(self.device)

    def pixels(self, image):
        """Processor output for one RGB 672 square image, ready for the vision tower."""
        if image.mode != "RGB" or image.size != (EDGE, EDGE):
            raise ValueError("expected an RGB 672 square image")
        out = self.proc.image_processor(images=[image], return_tensors="pt")
        if out["image_grid_thw"].tolist() != [GRID] or tuple(out["pixel_values"].shape) != (4 * CELLS, 1176):
            raise ValueError("unexpected grid or patch count")
        return out["pixel_values"].to(self.device, torch.bfloat16), out["image_grid_thw"].to(self.device)

    @torch.no_grad()
    def features(self, pixel_values, grid_thw, taps=TAPS):
        """Merger rows and the output of the tapped blocks, all in raster cell order: z [n*576, 3584], h{k} [n*576, 4, 1280]."""
        taps = tuple(taps)
        n = len(grid_thw)
        if (grid_thw.tolist() != [GRID] * n or tuple(pixel_values.shape) != (4 * CELLS * n, 1176)
                or len(set(taps)) != len(taps) or not all(type(k) is int and 1 <= k <= 32 for k in taps)):
            raise ValueError("expected 672 square images and distinct blocks from 1 to 32")
        found = {}
        handles = [self.vi.blocks[k - 1].register_forward_hook(
            lambda module, args, out, k=k: found.__setitem__(k, out)) for k in taps]
        try:
            z = self.vi(pixel_values, grid_thw=grid_thw)
        finally:
            for handle in handles:
                handle.remove()
        # The merger already restored raster order; only the block outputs need the inverse applied once.
        inverse = self.inverse.repeat(n) + torch.arange(n, device=self.device).repeat_interleave(CELLS) * CELLS
        feats = {f"h{k}": found[k].reshape(n * CELLS, 4, HIDDEN).index_select(0, inverse) for k in taps}
        feats["z"] = z
        if (tuple(z.shape) != (n * CELLS, WIDTH) or z.dtype != torch.bfloat16
                or not all(bool(torch.isfinite(t).all()) for t in feats.values())):
            raise ValueError("vision features have the wrong shape, dtype or values")
        return feats

    def stock_inputs(self, ref_rgb, qry_rgb, prompt: str) -> BatchFeature:
        """Library inputs of one question over the two images; their ids must equal `LM.ids_for`."""
        text = self.lm.template(prompt)
        batch = self.proc(text=[text], images=[ref_rgb, qry_rgb], return_tensors="pt")
        if not torch.equal(batch["input_ids"], self.lm.ids_for(text, [CELLS, CELLS])) or not bool(batch["attention_mask"].all()):
            raise ValueError("processor ids differ from the rebuilt ids")
        return BatchFeature(data=dict(
            input_ids=batch["input_ids"].to(self.device), attention_mask=batch["attention_mask"].to(self.device),
            pixel_values=batch["pixel_values"].to(self.device, torch.bfloat16),
            image_grid_thw=batch["image_grid_thw"].to(self.device)), tensor_type="pt")

    @torch.no_grad()
    def stock_first_logits(self, batch, sequence: bool = False) -> torch.Tensor:
        """Library logits of the prediction row: the whole sequence through the head, or the last row only."""
        if sequence:
            return self.model(**batch, use_cache=False).logits[0, -1].clone()
        hidden = self.model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1:]
        return self.model.lm_head(hidden)[0, 0]

    @torch.no_grad()
    def vit_split_check(self, *images) -> dict:
        """Largest gap, per tap and for the merger rows, between separate and joint vision calls."""
        both = self.features(torch.cat([px for px, _ in images]), torch.cat([grid for _, grid in images]))
        one = [self.features(*image) for image in images]
        return {key: max(float((both[key][s * CELLS:(s + 1) * CELLS].float() - part[key].float()).abs().max())
                         for s, part in enumerate(one)) for key in both}
