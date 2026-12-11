"""Differentiable Fourier compression for the Transformers 4.51.3 Qwen2.5-VL path."""

import math
from fractions import Fraction

import torch
from torch.nn.functional import cross_entropy
from transformers import Qwen2_5_VLForConditionalGeneration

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


class FourierQwenForTraining(Qwen2_5_VLForConditionalGeneration):
    accepts_loss_kwargs = True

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
