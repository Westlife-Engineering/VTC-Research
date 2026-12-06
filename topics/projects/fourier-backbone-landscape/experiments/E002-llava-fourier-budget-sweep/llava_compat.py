"""Auditable compatibility helpers for haotian-liu/LLaVA@c121f043 under transformers==4.40.2.

Two minimal, idempotent patches shared by all five arms (Vanilla + Fourier 256/144/64/36):
1. ``patch_llava_transformers_compat``: accepts ``cache_position`` in
   ``LlavaLlamaForCausalLM.forward`` and forwards it to ``LlamaForCausalLM.forward``.
2. ``patch_llava_local_vision_tower``: resolves ``openai/clip-vit-large-patch14-336``
   directly to a verified local directory so offline loading never depends on CWD or
   ``refs/main`` in the HF Hub cache.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch

EXPECTED_LLAVA_COMMIT = "c121f0432da27facab705978f83c4ada465e46fd"
DEFAULT_CLIP_ID = "openai/clip-vit-large-patch14-336"
REQUIRED_CLIP_FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")


def patch_fingerprint() -> str:
    """Return SHA-256 hex digest of this compatibility module for run provenance."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def patch_llava_transformers_compat():
    """Patch ``LlavaLlamaForCausalLM.forward`` to accept and pass ``cache_position``."""
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    from transformers import LlamaForCausalLM

    if getattr(LlavaLlamaForCausalLM, "_vtc_cache_position_patched", False):
        return LlavaLlamaForCausalLM

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, object]:
        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes,
            )
            # If multimodal expansion changed the sequence length vs a pre-expansion
            # cache_position, let LlamaModel recompute cache_position from inputs_embeds.
            if (
                inputs_embeds is not None
                and cache_position is not None
                and cache_position.shape[0] != inputs_embeds.shape[1]
            ):
                cache_position = None

        return LlamaForCausalLM.forward(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

    LlavaLlamaForCausalLM.forward = forward
    LlavaLlamaForCausalLM._vtc_cache_position_patched = True
    LlavaLlamaForCausalLM._vtc_compat_sha256 = patch_fingerprint()
    return LlavaLlamaForCausalLM


def resolve_local_clip_dir(clip_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve and validate the local CLIP-L/14-336 directory."""
    if clip_dir is None:
        assets_home = Path(os.environ.get("VTC_ASSETS_HOME", "~/vtc-assets")).expanduser()
        clip_dir = assets_home / "models" / DEFAULT_CLIP_ID
    resolved = Path(clip_dir).expanduser().resolve()
    missing = [name for name in REQUIRED_CLIP_FILES if not (resolved / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Local CLIP directory {resolved} is missing required files: {missing}. "
            "Run prepare_weights.py or set VTC_ASSETS_HOME / clip_dir explicitly."
        )
    return resolved


def patch_llava_local_vision_tower(
    clip_dir: Optional[Union[str, Path]] = None,
    target_id: str = DEFAULT_CLIP_ID,
):
    """Redirect ``CLIPVisionTower`` from Hub ID ``target_id`` to a verified local path."""
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower

    resolved_str = str(resolve_local_clip_dir(clip_dir))
    orig_init = getattr(CLIPVisionTower, "_vtc_orig_init", CLIPVisionTower.__init__)

    def patched_init(self, vision_tower, args, delay_load=False):
        self._vtc_original_vision_tower = vision_tower
        if vision_tower == target_id:
            vision_tower = resolved_str
        return orig_init(self, vision_tower, args, delay_load=delay_load)

    CLIPVisionTower._vtc_orig_init = orig_init
    CLIPVisionTower.__init__ = patched_init
    CLIPVisionTower._vtc_local_vision_tower = resolved_str
    return CLIPVisionTower


def apply_llava_compat(clip_dir: Optional[Union[str, Path]] = None) -> dict:
    """Apply both LLaVA compatibility patches and return provenance metadata."""
    patch_llava_transformers_compat()
    resolved = resolve_local_clip_dir(clip_dir)
    patch_llava_local_vision_tower(resolved)
    return {
        "expected_llava_commit": EXPECTED_LLAVA_COMMIT,
        "compat_sha256": patch_fingerprint(),
        "local_clip_dir": str(resolved),
    }
