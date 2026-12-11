"""Differentiable Fourier compression for the Transformers 4.51.3 Qwen2.5-VL path."""

import math
import types
from fractions import Fraction

import torch
from torch.nn.functional import cross_entropy, scaled_dot_product_attention
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionSdpaAttention,
    apply_rotary_pos_emb_vision,
)

FOURIER_COMMIT = "3e30ffa8dd24fde54f1326cacf217529344f6a16"
SUPPORTED_RATIOS = (Fraction(3, 4), Fraction(2, 3), Fraction(1, 2))
MERGE_SIZE = 2


def parse_ratio(value):
    ratio = Fraction(value)
    if ratio not in SUPPORTED_RATIOS:
        raise ValueError(f"Expected a Fourier side ratio of 3/4, 2/3 or 1/2, got {value}")
    return ratio


def compression_config(ratio):
    return {
        "fourier_commit": FOURIER_COMMIT,
        "side_ratio": str(ratio),
        "norm": "ortho",
        "placement": "after_qwen_vision_merger",
    }


def compressed_grid(original_grid, ratio):
    """Return dimensions in the original patch units used by Qwen's mRoPE."""
    spatial = original_grid[:, 1:] // MERGE_SIZE
    keep = (spatial * ratio.numerator // ratio.denominator).clamp_min(1)
    return torch.cat((original_grid[:, :1], keep * MERGE_SIZE), dim=1)


def dct(x):
    shape = x.shape
    length = shape[-1]
    rows = x.reshape(-1, length)
    ordered = torch.cat((rows[:, ::2], rows[:, 1::2].flip((1,))), dim=1)
    spectrum = torch.fft.fft(ordered, dim=1)
    angle = -torch.arange(length, device=x.device, dtype=x.dtype) * math.pi / (2 * length)
    values = spectrum.real * angle.cos() - spectrum.imag * angle.sin()
    dc = values[:, :1] / (math.sqrt(length) * 2)
    ac = values[:, 1:] / (math.sqrt(length / 2) * 2)
    return 2 * torch.cat((dc, ac), dim=1).reshape(shape)


def idct(x):
    shape = x.shape
    length = shape[-1]
    rows = x.reshape(-1, length) / 2
    dc = rows[:, :1] * (math.sqrt(length) * 2)
    ac = rows[:, 1:] * (math.sqrt(length / 2) * 2)
    real = torch.cat((dc, ac), dim=1)
    imag = torch.cat((real[:, :1] * 0, -real.flip((1,))[:, :-1]), dim=1)
    angle = torch.arange(length, device=x.device, dtype=x.dtype) * math.pi / (2 * length)
    cos, sin = angle.cos(), angle.sin()
    spectrum = torch.complex(real * cos - imag * sin, real * sin + imag * cos)
    ordered = torch.fft.ifft(spectrum, dim=1).real
    odd_count = length // 2
    even = ordered[:, : length - odd_count]
    odd = ordered.flip((1,))[:, :odd_count]
    interleaved = torch.stack((even[:, :odd_count], odd), dim=2).flatten(1)
    return torch.cat((interleaved, even[:, odd_count:]), dim=1).reshape(shape)


def compress_visual(features, original_grid, llm_grid):
    """Apply per-image post-merger 2D DCT, rectangular crop, and inverse DCT."""
    old_grids = original_grid.tolist()
    new_grids = llm_grid.tolist()
    lengths = [t * (h // MERGE_SIZE) * (w // MERGE_SIZE) for t, h, w in old_grids]
    result = []
    for chunk, (t, h, w), (_, h_new, w_new) in zip(
        features.split(lengths), old_grids, new_grids, strict=True
    ):
        h, w, h_new, w_new = [side // MERGE_SIZE for side in (h, w, h_new, w_new)]
        channels = chunk.shape[-1]
        spatial = chunk.reshape(t, h * w, channels).float().transpose(-1, -2)
        spatial = spatial.reshape(t, channels, h, w)
        spectrum = dct(dct(spatial).transpose(-1, -2)).transpose(-1, -2)
        low = spectrum[..., :h_new, :w_new]
        restored = idct(low.transpose(-1, -2)).transpose(-1, -2)
        restored = idct(restored)
        result.append(restored.flatten(-2).transpose(-1, -2).reshape(-1, channels))
    return torch.cat(result, dim=0).to(features.dtype)


def _block_diagonal_sdpa(q, k, v, cu_seqlens):
    """Exact block-diagonal SDPA along cu_seqlens without an O(L^2) dense boolean mask."""
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    if not lengths:
        return q.new_empty(q.shape)
    if len(lengths) == 1:
        out = scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
        )
        return out.squeeze(0).transpose(0, 1)
    if len(set(lengths)) == 1:
        chunk_len = lengths[0]
        batch = len(lengths)
        out = scaled_dot_product_attention(
            q.reshape(batch, chunk_len, q.shape[1], q.shape[2]).transpose(1, 2),
            k.reshape(batch, chunk_len, k.shape[1], k.shape[2]).transpose(1, 2),
            v.reshape(batch, chunk_len, v.shape[1], v.shape[2]).transpose(1, 2),
            dropout_p=0.0,
        )
        return out.transpose(1, 2).reshape(q.shape)

    q_chunks = q.split(lengths, dim=0)
    k_chunks = k.split(lengths, dim=0)
    v_chunks = v.split(lengths, dim=0)
    groups = {}
    for idx, chunk_len in enumerate(lengths):
        if chunk_len > 0:
            groups.setdefault(chunk_len, []).append(idx)
    out_chunks = [None] * len(lengths)
    for chunk_len, idxs in groups.items():
        if len(idxs) == 1:
            i = idxs[0]
            out = scaled_dot_product_attention(
                q_chunks[i].transpose(0, 1).unsqueeze(0),
                k_chunks[i].transpose(0, 1).unsqueeze(0),
                v_chunks[i].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
            )
            out_chunks[i] = out.squeeze(0).transpose(0, 1)
        else:
            qb = torch.stack([q_chunks[i] for i in idxs], dim=0).transpose(1, 2)
            kb = torch.stack([k_chunks[i] for i in idxs], dim=0).transpose(1, 2)
            vb = torch.stack([v_chunks[i] for i in idxs], dim=0).transpose(1, 2)
            out = scaled_dot_product_attention(qb, kb, vb, dropout_p=0.0).transpose(1, 2)
            for pos, i in enumerate(idxs):
                out_chunks[i] = out[pos]
    return torch.cat([chunk for chunk in out_chunks if chunk is not None], dim=0)


def _fast_vision_sdpa_forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    if position_embeddings is None:
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos, sin = emb.cos(), emb.sin()
    else:
        cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    attn_output = _block_diagonal_sdpa(q, k, v, cu_seqlens)
    attn_output = attn_output.reshape(seq_length, -1)
    return self.proj(attn_output)


def patch_block_diagonal_vision_sdpa(model):
    """Replace O(L^2) dense-mask vision SDPA on this model instance with exact block-diagonal SDPA."""
    patched = 0
    for module in model.visual.modules():
        if isinstance(module, Qwen2_5_VLVisionSdpaAttention):
            module.forward = types.MethodType(_fast_vision_sdpa_forward, module)
            patched += 1
    return patched


class FourierQwenForTraining(Qwen2_5_VLForConditionalGeneration):
    accepts_loss_kwargs = True

    def __init__(self, config):
        super().__init__(config)
        patch_block_diagonal_vision_sdpa(self)

    def prepare_multimodal_inputs(self, input_ids, attention_mask, pixel_values, image_grid_thw):
        if self.config.vision_config.spatial_merge_size != MERGE_SIZE:
            raise ValueError("Expected Qwen's 2-by-2 spatial merger")
        ratio = parse_ratio(self.config.fourier_compression["side_ratio"])
        embeddings = self.model.embed_tokens(input_ids)
        image_mask = input_ids.eq(self.config.image_token_id)
        if pixel_values is None:
            if image_grid_thw is not None or image_mask.any():
                raise ValueError("Image placeholders require image inputs")
            if self.training:
                # Every ZeRO-3 rank must traverse the same visual parameters in
                # forward and backward, including when this rank only has text.
                side = MERGE_SIZE * 2
                patch = self.visual.patch_embed
                width = patch.in_channels * patch.temporal_patch_size * patch.patch_size**2
                pixels = embeddings.new_zeros((side * side, width), dtype=self.visual.dtype)
                grid = input_ids.new_tensor([[1, side, side]])
                dummy = self.visual(pixels, grid_thw=grid)
                embeddings = embeddings + dummy[0, 0].to(embeddings.dtype) * 0
            llm_grid = None
        else:
            if image_grid_thw is None:
                raise ValueError("Image pixels require their original patch grids")
            visual = self.visual(pixel_values.to(dtype=self.visual.dtype), grid_thw=image_grid_thw)
            llm_grid = compressed_grid(image_grid_thw, ratio)
            visual = compress_visual(visual, image_grid_thw, llm_grid)
            if int(image_mask.sum()) != visual.shape[0]:
                raise ValueError("Fourier image placeholders and embeddings have different lengths")
            embeddings = embeddings.masked_scatter(
                image_mask.unsqueeze(-1), visual.to(embeddings.device, embeddings.dtype)
            )

        position_ids, rope_deltas = self.get_rope_index(
            input_ids, image_grid_thw=llm_grid, attention_mask=attention_mask
        )
        return embeddings, position_ids, rope_deltas

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        pixel_values=None,
        image_grid_thw=None,
        num_items_in_batch=None,
    ):
        embeddings, position_ids, _ = self.prepare_multimodal_inputs(
            input_ids, attention_mask, pixel_values, image_grid_thw
        )
        outputs = self.model(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=embeddings,
            use_cache=False,
            return_dict=True,
        )

        hidden = outputs.last_hidden_state
        if labels is None:
            return {"logits": self.lm_head(hidden)}

        # Qwen uses a shifted language-model loss. Gather supervised positions
        # before the large vocabulary projection to avoid allocating ignored logits.
        targets = labels[:, 1:]
        supervised = targets.ne(-100)
        if not bool(supervised.any()):
            # Traverse lm_head with zero weight so ZeRO-3 ranks stay synchronized without NaN loss.
            return {"loss": self.lm_head(hidden[:, :1, :]).float().sum() * 0.0}
        logits = self.lm_head(hidden[:, :-1, :][supervised]).float()
        targets = targets[supervised]
        if num_items_in_batch is None:
            loss = cross_entropy(logits, targets)
        else:
            loss = cross_entropy(logits, targets, reduction="sum") / num_items_in_batch
        return {"loss": loss}
