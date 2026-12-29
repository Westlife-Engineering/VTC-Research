"""Shared 672² pixel tensors: one resizer for both models, plus digests for the records."""
from __future__ import annotations

import hashlib

from PIL import Image
import torch

from .config import QWEN_DIR
from .runlog import tensor_digest

EDGE = 672
_processor = None


def image_processor():
    global _processor
    if _processor is None:
        from transformers import AutoProcessor
        _processor = AutoProcessor.from_pretrained(QWEN_DIR, local_files_only=True, use_fast=False).image_processor
    return _processor


def rgb(path, edge: int = EDGE) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB").resize((edge, edge), Image.Resampling.BICUBIC)


def resized_digest(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.width}x{image.height}\n".encode() + image.tobytes()).hexdigest()


def pixels(images, edge: int = EDGE):
    """Native-size RGB images -> BF16 patch tensor and THW grid, as the native Qwen processor computes them."""
    squares = [image.resize((edge, edge), Image.Resampling.BICUBIC) for image in images]
    out = image_processor()(images=squares, return_tensors="pt")
    grid = out["image_grid_thw"]
    if grid.tolist() != [[1, edge // 14, edge // 14]] * len(images):
        raise ValueError(f"unexpected grid {grid.tolist()}")
    return out["pixel_values"].to(torch.bfloat16), grid


def load(path, device=None):
    """One native image -> (BF16 patches, THW grid) of the shared processor, moved to `device` when given."""
    px, grid = pixels([rgb(path)])
    return (px.to(device), grid.to(device)) if device is not None else (px, grid)
