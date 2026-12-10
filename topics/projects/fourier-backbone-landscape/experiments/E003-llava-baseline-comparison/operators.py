"""Single-image baseline operators on the pinned LLaVA 1.5 model."""

import importlib.util
import sys
from contextvars import ContextVar
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from assets import checkpoint, code_path

PROMPT = ContextVar("selector_prompt", default=None)


def source_module(arm, name):
    source = code_path(arm) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"upstream_{arm}_{name}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def condition(text):
    for suffix in (
        "\nAnswer the question using a single word or phrase.",
        "\nAnswer with the option's letter from the given choices directly.",
    ):
        text = text.removesuffix(suffix).rstrip()
    return text.replace("<image>\n", "").strip()


def install_visionzip(model, dominant, contextual):
    sys.path.insert(0, str(code_path("visionzip")))
    from transformers.models.clip.modeling_clip import CLIPAttention, CLIPEncoderLayer
    from visionzip.clip_encoder import CLIPVisionTower_VisionZip
    from visionzip.utils import CLIP_EncoderLayer_forward, CLIPAttention_forward, apply_info

    tower = model.get_vision_tower()
    clip = tower.vision_tower
    if any(type(layer.self_attn) is not CLIPAttention for layer in clip.vision_model.encoder.layers):
        raise RuntimeError("VisionZip needs the pinned eager CLIP attention class")
    CLIPAttention.forward = CLIPAttention_forward
    CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
    apply_info(clip, dominant_num=dominant - 1, contextual_num=contextual)
    tower.forward = MethodType(CLIPVisionTower_VisionZip.forward, tower)

    def encode(self, images):
        features, indices = self.get_vision_tower()(images)
        self.vtc_selected = indices
        return self.get_model().mm_projector(features)

    model.encode_images = MethodType(encode, model)


def install_tokenpacker(model):
    tower = model.get_vision_tower()
    upstream = source_module("tokenpacker", "clip_encoder").CLIPVisionTower

    # The upstream tensor branch uses exactly the same CLIP forward and device
    # transfers, then returns both single- and multi-layer hidden states.
    tower.feature_select = MethodType(upstream.feature_select, tower)
    tower.forward = MethodType(upstream.forward, tower)


def install_mqt(model, budget):
    def encode(self, images):
        return self.get_model().query_abstractor(self.get_vision_tower()(images), num_visual_tokens=budget)

    model.encode_images = MethodType(encode, model)


def dpp_indices(projected, image_features, text_features, budget):
    """CDPruner 9541616, llava_arch.py:141-187, with the published LLaVA relevance sign."""
    image_normalized = (projected / projected.norm(dim=-1, keepdim=True)).float()
    similarity = image_normalized @ image_normalized.transpose(1, 2)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    relevance = (-(image_features @ text_features.t())).mean(dim=-1)
    relevance = (relevance - relevance.min() + 1e-6) / (relevance.max() - relevance.min())
    kernel = relevance.unsqueeze(2) * similarity * relevance.unsqueeze(1)
    batch, length = projected.shape[:2]
    device = projected.device
    if not 1 <= budget <= length:
        raise ValueError(f"CDPruner budget {budget} exceeds visual grid {length}")
    positions = torch.arange(batch, device=device)
    cis = torch.zeros((budget, batch, length), device=device, dtype=kernel.dtype)
    diagonals = torch.diagonal(kernel, dim1=1, dim2=2).clone()
    selected = torch.empty((budget, batch), dtype=torch.long, device=device)
    for i in range(budget):
        column = diagonals.argmax(dim=-1)
        selected[i] = column
        residual = torch.einsum("tb,tbn->bn", cis[:i, positions, column], cis[:i])
        coefficient = (kernel[positions, column] - residual) / diagonals[positions, column].sqrt().unsqueeze(-1)
        cis[i] = coefficient
        diagonals -= coefficient.square()
        diagonals[positions, column] = -float("inf")
    return selected.t().sort(dim=-1).values, kernel, cis


def install_cdpruner(model, budget):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

    clip = checkpoint("clip")
    tower = model.get_vision_tower()
    device = tower.device
    text_model = CLIPTextModelWithProjection.from_pretrained(
        clip, torch_dtype=torch.float32, device_map={"": device.index}, low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    text_tokenizer = CLIPTokenizerFast.from_pretrained(clip, local_files_only=True)
    weight = torch.load(clip / "pytorch_model.bin", map_location="cpu",
                        weights_only=True, mmap=True)["visual_projection.weight"]
    text_model.register_buffer(
        "vtc_visual_projection", weight.to(device=device, dtype=torch.float32), persistent=False
    )
    model.vtc_clip_text = text_model
    max_positions = text_model.config.max_position_embeddings

    def clip_embeddings(features, text):
        features_for_text = tower.vision_tower.vision_model.post_layernorm(features)
        image_embed = F.linear(features_for_text.float(), text_model.vtc_visual_projection)
        seq = text_tokenizer(text=text, return_tensors="pt", verbose=False)
        rest = -seq.input_ids.shape[1] % max_positions
        # Match the authors' pad/segment rule, including each segment's mask.
        tokens = dict((key, F.pad(value, (0, rest)).reshape(-1, max_positions).to(device))
                      for key, value in seq.items())
        # HF 4.40.2 builds its causal mask with torch.full before casting it.
        # LLaVA loading can leave the process default at FP16, which cannot hold
        # the minimum finite value requested by the FP32 text transformer.
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            text_embed = text_model(**tokens).text_embeds
        finally:
            torch.set_default_dtype(default_dtype)
        return image_embed, text_embed

    def prune(projected, image_embed, text_embed):
        selected, kernel, coefficients = dpp_indices(projected, image_embed, text_embed, budget)
        if model.vtc_check_numerics:
            if not torch.isfinite(kernel).all() or not torch.isfinite(coefficients).all():
                raise ValueError("Nonfinite CDPruner kernel or DPP residual")
            if selected.unique().numel() != budget:
                raise ValueError("CDPruner selected duplicate tokens")
        model.vtc_selected = selected
        return projected.gather(1, selected.unsqueeze(-1).expand(-1, -1, projected.shape[-1]))

    def encode(self, images):
        text = PROMPT.get()
        if not text:
            raise ValueError("CDPruner requires the question text alongside the image")
        features = self.get_vision_tower()(images)
        image_embed, text_embed = self.vtc_clip_embeddings(features, text)
        projected = self.get_model().mm_projector(features)
        return self.vtc_prune(projected, image_embed, text_embed)

    model.vtc_clip_embeddings = clip_embeddings
    model.vtc_prune = prune
    model.encode_images = MethodType(encode, model)
    return {"clip_text": str(next(text_model.parameters()).device),
            "visual_projection": str(text_model.vtc_visual_projection.device)}
