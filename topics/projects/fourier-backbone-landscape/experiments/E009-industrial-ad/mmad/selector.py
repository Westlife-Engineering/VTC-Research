"""Frozen VisionSelector 3B head on one Qwen2.5-VL-3B image at a time."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

REVISION = "ac2d08a1957b6154bd8bd77c273e55055d71d7d6"
CODE_REVISION = "0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1"
HOST_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
PREFIX = "visual.importance_scorer."
INPUT_WIDTH = 2048
PROJECTION_WIDTH = 1024
CELLS = 576
KEEP = 256
GRID = (1, 48, 48)
PIXEL_SHAPE = (2304, 1176)
SHAPES = {
    f"{layer}.{parameter}": shape
    for layer in ("k_proj", "q_proj")
    for parameter, shape in (("weight", (PROJECTION_WIDTH, INPUT_WIDTH)), ("bias", (PROJECTION_WIDTH,)))
}


class VisionSelector(nn.Module):
    """Score raster-ordered post-merger rows with the author's 3B projections."""

    def __init__(self, head_path: str | Path, device: str | torch.device):
        super().__init__()
        with safe_open(head_path, framework="pt", device="cpu") as file:
            if (file.metadata() or {}).get("revision") != REVISION or set(file.keys()) != set(SHAPES):
                raise ValueError("Unexpected VisionSelector 3B head revision or keys")
            state = {name: file.get_tensor(name) for name in SHAPES}
        for name, value in state.items():
            if value.dtype != torch.bfloat16 or tuple(value.shape) != SHAPES[name] or not torch.isfinite(value).all():
                raise ValueError(f"Invalid published projection tensor {name}")
        self.q_proj = nn.Linear(INPUT_WIDTH, PROJECTION_WIDTH, device="meta", dtype=torch.bfloat16)
        self.k_proj = nn.Linear(INPUT_WIDTH, PROJECTION_WIDTH, device="meta", dtype=torch.bfloat16)
        self.load_state_dict({name: value.to(device) for name, value in state.items()}, strict=True, assign=True)
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def scores(self, rows: torch.Tensor) -> torch.Tensor:
        if (rows.shape != (CELLS, INPUT_WIDTH) or rows.dtype != torch.bfloat16
                or rows.device != self.q_proj.weight.device):
            raise ValueError("Expected one image's 576 BF16 rows, aligned with the 3B scorer device")
        # Preserve the author's operation order and BF16 arithmetic, including the N×N matrix.
        inputs = rows.unsqueeze(0)
        keys = self.k_proj(inputs)
        queries = self.q_proj(inputs)
        attention = torch.matmul(queries, keys.transpose(-2, -1)) / (PROJECTION_WIDTH ** 0.5)
        return attention.mean(dim=-1).squeeze(0)

    @torch.inference_mode()
    def select(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor, vanilla_visual: torch.Tensor,
    ) -> torch.Tensor:
        if (pixel_values.shape != PIXEL_SHAPE or image_grid_thw.shape != (1, 3)
                or tuple(image_grid_thw[0].tolist()) != GRID):
            raise ValueError("VisionSelector requires one 672×672 processor image per selection")
        scores = self.scores(vanilla_visual)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite VisionSelector 3B scores")
        # Official hard selection defines tie behavior via torch.topk on the running device.
        return scores.topk(KEEP, dim=0).indices.sort().values
