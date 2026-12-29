"""AD-Copilot (0081f9…): comparison-aware vision tower, compare-encoder decomposition, stock and packed paths.

The stock path compares the first image with itself and the second with the first, and gives every image
576 raw merger rows followed by 100 comparison rows. The decomposition here reproduces the stock calls
and additionally returns the pre-aggregation features that the plan intervenes on.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json

import torch
import transformers

from .config import AD_DIR, NO, YES, load_pilot
from .lm import LM

TAPS = (7, 8, 15, 16, 23, 24, 31, 32)
CELLS, CMP, EDGE, WIDTH, HIDDEN = 576, 100, 672, 3584, 1280
GRID = [1, 48, 48]
PER_IMAGE = CELLS + CMP
LETTERS = list(range(32, 41))
BF = torch.bfloat16


def source(path=AD_DIR):
    spec = importlib.util.spec_from_file_location("e002_modeling_ad_copilot", path / "modeling_ad_copilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mapped_keys(index):
    """Checkpoint keys of the release -> module keys after the transformers conversion."""
    out = []
    for key in index:
        if key.startswith("visual."):
            out.append("model." + key)
        elif key.startswith("model.") and not key.startswith(("model.visual.", "model.language_model.")):
            out.append("model.language_model." + key[len("model."):])
        else:
            out.append(key)
    return out


class ADHost:
    def __init__(self, prefix: str | None = None):
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly one GPU to the host")
        if torch.__version__ != "2.4.1+cu121" or transformers.__version__ != "4.55.4":
            raise ValueError("E002 runs on torch 2.4.1+cu121 with transformers 4.55.4")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        module = source()
        config = module.ADCopilotConfig.from_pretrained(AD_DIR)
        vision, text = config.vision_config, config.text_config
        if (vision.compare_token_size != CMP or not config.sequence_compare or vision.depth != 32
                or list(vision.fullatt_block_indexes) != [7, 15, 23, 31] or text.num_hidden_layers != 28):
            raise ValueError("AD-Copilot config differs from the pinned architecture")
        self.model, info = module.ADCopilotVLForConditionalGeneration.from_pretrained(
            AD_DIR, config=config, torch_dtype=BF, attn_implementation="sdpa", device_map={"": 0},
            output_loading_info=True)
        if any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"checkpoint does not load cleanly: {info}")
        self.model.eval().requires_grad_(False)
        self.proc = module.ADCopilotProcessor.from_pretrained(AD_DIR)
        self.modeling_sha256 = hashlib.sha256((AD_DIR / "modeling_ad_copilot.py").read_bytes()).hexdigest()
        self.vi = self.model.visual
        self.enc = self.vi.compare_visual_encoder
        self.lm = LM(self.model, self.proc.tokenizer, prefix or load_pilot()["qa"]["prefix"])
        index = json.loads((AD_DIR / "model.safetensors.index.json").read_text())["weight_map"]
        state = self.model.state_dict()
        if set(mapped_keys(index)) != set(state) or len(index) != 765:
            raise ValueError("loaded tensors differ from the snapshot index")
        if not all(p.dtype == BF and p.device == self.device and not p.requires_grad for p in self.model.parameters()):
            raise ValueError("every parameter must be frozen BF16 on the device")
        if (self.vi.config._attn_implementation != "sdpa" or self.lm.text.config._attn_implementation != "sdpa"
                or self.enc.config._attn_implementation != "sdpa"):
            raise ValueError("tower, compare encoder and text model must all be SDPA")
        if self.model.config.image_token_id != 151655 or text.rope_scaling["mrope_section"] != [16, 24, 24]:
            raise ValueError("unexpected image token or M-RoPE sections")
        encode = lambda text_: self.proc.tokenizer.encode(text_, add_special_tokens=False)
        if encode("Yes") != [YES] or encode("No") != [NO] or [encode(c)[0] for c in "ABCDEFGHI"] != LETTERS:
            raise ValueError("answer tokens differ from the verified ids")
        order, _ = self.vi.get_window_index(torch.tensor([GRID]))
        pair, _ = self.vi.get_window_index(torch.tensor([GRID, GRID]))
        if sorted(order.tolist()) != list(range(CELLS)) or pair.tolist() != order.tolist() + (order + CELLS).tolist():
            raise ValueError("window order is not the expected permutation of the cells")
        self.inverse = order.argsort().to(self.device)

    def grid(self, n: int) -> torch.Tensor:
        return torch.tensor([GRID] * n, device=self.device)

    @torch.no_grad()
    def vision(self, pixel_values, n: int, taps=TAPS):
        """Stock tower call over n images.

        Per image: block taps h{k} [576, 4, 1280] and merger rows z [576, 3584] in raster order, and the
        pre-merger rows pre [2304, 1280] in window order. Also the stock comparison rows [n, 100, 3584].
        """
        taps = tuple(taps)
        if tuple(pixel_values.shape) != (4 * CELLS * n, 1176) or len(set(taps)) != len(taps):
            raise ValueError("expected 672 square images and distinct taps")
        found, captured = {}, {}

        def tap(k):
            def hook(module, args, out):
                found[k] = out
            return hook

        def pre(module, args):
            captured["pre"] = args[0]
        handles = [self.vi.blocks[k - 1].register_forward_hook(tap(k)) for k in taps]
        handles.append(self.vi.merger.register_forward_pre_hook(pre))
        try:
            merged, compare = self.vi(pixel_values.to(BF), grid_thw=self.grid(n))
        finally:
            for handle in handles:
                handle.remove()
        if tuple(merged.shape) != (n * CELLS, WIDTH) or tuple(compare.shape) != (n, CMP, WIDTH):
            raise ValueError("unexpected tower output shapes")
        out = []
        for s in range(n):
            feats = {f"h{k}": found[k].reshape(n * CELLS, 4, HIDDEN)[s * CELLS:(s + 1) * CELLS].index_select(0, self.inverse)
                     for k in taps}
            feats.update(z=merged[s * CELLS:(s + 1) * CELLS], pre=captured["pre"][s * 4 * CELLS:(s + 1) * 4 * CELLS])
            if not all(bool(torch.isfinite(t).all()) for t in feats.values()):
                raise ValueError("nonfinite vision features")
            out.append(feats)
        return out, compare

    def pair(self, ref_px, qry_px, taps=TAPS):
        """Stock two-image pass: the reference compares with itself, the query with the reference."""
        feats, compare = self.vision(torch.cat([ref_px, qry_px]), 2, taps)
        return dict(ref=feats[0], qry=feats[1], cmp_ref=compare[0], cmp_qry=compare[1])

    def compare(self, currents, taps=()):
        """Reproduce `ADCopilotCompareVisualEncoder.forward` over pre-merger rows, keeping the pre-aggregation features."""
        enc = self.enc
        batched = torch.stack(currents)
        n = len(currents)
        mask = torch.ones(n, batched.shape[1], dtype=torch.bool, device=batched.device)
        previous = batched.roll(1, 0)
        if n > 1 and enc.sequence_compare:
            previous[0] = previous[1]
        encoded = enc._encoder_forward(batched, previous, mask, mask)
        return dict(encoded=encoded, rows=self.aggregate(encoded, mask))

    def aggregate(self, encoded, mask=None):
        """Learned queries over pre-aggregation features [n, 2304, 1280] -> comparison rows [n, 100, 3584]."""
        enc = self.enc
        n = encoded.shape[0]
        mask = torch.ones(n, encoded.shape[1], dtype=torch.bool, device=encoded.device) if mask is None else mask
        queries = enc.query_embeddings.unsqueeze(0).expand(n, -1, -1)
        attended = enc._decoder_forward(queries, encoded, torch.ones(n, CMP, dtype=torch.bool, device=encoded.device), mask)
        return enc.compare_projector(attended.reshape(-1, enc.hidden_size)).view(n, CMP, WIDTH)

    def self_compare(self, qry_pre):
        """The query compared with itself, through the same two-image shapes as the stock paired call."""
        return self.compare([qry_pre, qry_pre])

    def ids(self, prompt: str) -> torch.Tensor:
        return self.lm.ids_for(self.lm.template(prompt), [PER_IMAGE, PER_IMAGE])

    def pack(self, prompt: str, ref: tuple, qry: tuple):
        """Two slots of (raw merger rows, comparison rows) at their original positions."""
        ids = self.ids(prompt)
        pos = self.lm.positions(ids, self.grid(2))
        return self.lm.assemble(ids, pos, [torch.cat(ref), torch.cat(qry)], prompt=prompt)

    def stock_inputs(self, prompt: str, ref_px, qry_px) -> dict:
        ids = self.ids(prompt).to(self.device)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.cat([ref_px, qry_px]),
                    image_grid_thw=self.grid(2))

    @torch.no_grad()
    def stock_first_logits(self, batch, sequence: bool = False) -> torch.Tensor:
        """Library logits of the prediction row: the last row through the head, or the whole sequence."""
        if sequence:
            return self.model(**batch, use_cache=False).logits[0, -1].clone()
        hidden = self.model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1:]
        return self.model.lm_head(hidden)[0, 0]
