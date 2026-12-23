"""Frozen-row S0 heads, loss, ranking, and simple visual readouts."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import Grid, WIDTH


HEADS = ("pointwise", "local", "global")


def local_mean(rows: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Mean of in-bounds 3×3 neighbors excluding the center (self on a 1×1 grid)."""
    if grid.n == 1:
        return rows
    spatial = rows.transpose(-1, -2).reshape(rows.size(0), rows.size(-1), grid.h, grid.w)
    summed = F.avg_pool2d(spatial, 3, stride=1, padding=1, divisor_override=1) - spatial
    valid = torch.ones_like(spatial[:1, :1])
    count = F.avg_pool2d(valid, 3, stride=1, padding=1, divisor_override=1) - 1
    return (summed / count).flatten(2).transpose(1, 2)


class S0Head(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        if kind not in HEADS:
            raise ValueError(f"unknown S0 head {kind!r}")
        self.kind = kind
        width = WIDTH if kind == "pointwise" else 2 * WIDTH
        hidden = 128 if kind == "pointwise" else 64
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, rows: torch.Tensor, grid: Grid) -> torch.Tensor:
        one_image = rows.ndim == 2
        batch = rows.unsqueeze(0) if one_image else rows
        weight = self.mlp[0].weight
        if (
            batch.ndim != 3
            or batch.size(0) == 0
            or batch.shape[1:] != (grid.n, WIDTH)
            or not batch.is_floating_point()
            or batch.device != weight.device
        ):
            raise ValueError("expected full post-merger [batch, cells, 3584] on the head device")
        x = batch.detach().to(dtype=weight.dtype)
        if self.kind == "local":
            x = torch.cat((x, x - local_mean(x, grid)), dim=-1)
        elif self.kind == "global":
            x = torch.cat((x, x - x.mean(dim=1, keepdim=True)), dim=-1)
        logits = self.mlp(x).squeeze(-1)
        return logits[0] if one_image else logits


def mask_loss(
    logits: torch.Tensor, coverage: torch.Tensor, pos_weight: float, *, soft: bool = False
) -> torch.Tensor:
    """Take the mean of per-image BCE values. Each image supplies all of its cells."""
    if (
        logits.ndim != 2
        or logits.shape != coverage.shape
        or logits.numel() == 0
        or not logits.is_floating_point()
        or not coverage.is_floating_point()
        or logits.device != coverage.device
        or not torch.isfinite(logits).all()
        or not torch.isfinite(coverage).all()
        or torch.any((coverage < 0) | (coverage > 1))
        or not math.isfinite(pos_weight)
        or pos_weight <= 0
    ):
        raise ValueError("invalid logits, coverage, or training positive weight")
    target = coverage.detach() if soft else coverage.detach() > 0
    per_cell = F.binary_cross_entropy_with_logits(
        logits, target.to(logits.dtype), pos_weight=logits.new_tensor(pos_weight), reduction="none"
    )
    return per_cell.mean(dim=1).mean()


def _validate_scores(scores: torch.Tensor):
    if scores.ndim != 1 or scores.numel() == 0 or not scores.is_floating_point():
        raise ValueError("expected one finite floating-point score per row")
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite S0 scores")


def rank_rows(scores: torch.Tensor) -> torch.Tensor:
    _validate_scores(scores)
    return torch.argsort(scores, descending=True, stable=True)


def budget_count(n: int, divisor: int) -> int:
    if type(n) is not int or n < 1 or type(divisor) is not int or divisor not in (3, 8):
        raise ValueError("expected a nonempty grid and retention 1/3 or 1/8")
    k = (2 * n + divisor) // (2 * divisor)
    if k < 1:
        raise ValueError("the rounded budget retains no visual rows")
    return k


def select_rows(rank: torch.Tensor, k: int) -> torch.Tensor:
    """Original-order indices compatible with the host's unchanged positions."""
    if (
        rank.ndim != 1
        or rank.dtype != torch.long
        or type(k) is not int
        or not 1 <= k <= rank.numel()
        or not torch.equal(rank.sort().values, torch.arange(rank.numel(), device=rank.device))
    ):
        raise ValueError("expected a complete nonduplicated ranking and a valid budget")
    return rank[:k].sort().values


def image_scores(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared by the host and detector. Accumulate the top-ceil(1%) mean in FP64."""
    _validate_scores(scores)
    top = scores.topk((len(scores) + 99) // 100).values.double()
    return top[0], top.mean().minimum(top[0])


def peak_quadrant(scores: torch.Tensor, grid: Grid) -> str:
    """Absolute quadrant of the highest-scoring cell center (ties use source order)."""
    if scores.shape != (grid.n,):
        raise ValueError("score count disagrees with quadrant grid")
    _validate_scores(scores)
    row, col = divmod(int(scores.argmax()), grid.w)
    vertical = "top" if 2 * row + 1 < grid.h else "bottom"
    horizontal = "left" if 2 * col + 1 < grid.w else "right"
    return f"{vertical}-{horizontal}"


def selected_mean(rows: torch.Tensor, rank: torch.Tensor, k: int) -> torch.Tensor:
    """Fixed-selection input to a separately trained visual linear probe."""
    if rows.shape != (rank.numel(), WIDTH) or rows.device != rank.device:
        raise ValueError("row tensor disagrees with the visual ranking")
    if not rows.is_floating_point() or not torch.isfinite(rows).all():
        raise ValueError("invalid visual readout features")
    return rows.detach()[select_rows(rank, k)].float().mean(dim=0)
