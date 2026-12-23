"""Fixed S0 optimization recipe for the 4,096-view experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch

from .geometry import Grid, WIDTH
from .head import S0Head, local_mean
from .manifest import hash_order


@dataclass(frozen=True)
class Recipe4096:
    train_views: int = 4096
    design_views: int = 512
    smoke_views: int = 128
    category_count: int = 24
    batch_size: int = 16
    epochs: int = 20
    reference_epoch: int = 8
    extension_epochs: int = 10
    smoke_steps: int = 80
    seed: int = 42
    max_lr: float = 5e-4
    final_lr: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    positive_cap: float = 20.0
    checkpoint_interval: int = 32

    @property
    def steps_per_epoch(self) -> int:
        return self.train_views // self.batch_size

    @property
    def updates(self) -> int:
        return self.steps_per_epoch * self.epochs

    @property
    def warmup_steps(self) -> int:
        return max(2, (self.updates + 10) // 20)

    def resolved(self) -> dict:
        return {
            **asdict(self),
            "steps_per_epoch": self.steps_per_epoch,
            "updates": self.updates,
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.updates - self.warmup_steps,
        }

    def learning_rate(self, update: int) -> float:
        """Use zero on the first update and the endpoint on the last update."""
        if not 1 <= update <= self.updates:
            raise ValueError("learning rate requires an update in the full training schedule")
        if update <= self.warmup_steps:
            return self.max_lr * (update - 1) / (self.warmup_steps - 1)
        progress = (update - self.warmup_steps) / (self.updates - self.warmup_steps)
        return self.final_lr + (self.max_lr - self.final_lr) * (1 + math.cos(math.pi * progress)) / 2

    def batches(
        self, ids: tuple[str, ...], *, smoke: bool, start_epoch: int = 0,
    ) -> tuple[tuple[int, ...], ...]:
        total_epochs = self.extension_epochs if start_epoch else self.epochs
        limit = self.smoke_steps if smoke else total_epochs * self.steps_per_epoch
        order = []
        for epoch in range(start_epoch, start_epoch + math.ceil(limit * self.batch_size / len(ids))):
            indices = sorted(
                range(len(ids)),
                key=lambda index: hash_order(self.seed, f"epoch-{epoch}", ids[index]),
            )
            order.extend(
                tuple(indices[start : start + self.batch_size])
                for start in range(0, len(ids), self.batch_size)
            )
        return tuple(order[:limit])


class NormalizedS0Head(S0Head):
    """Score normalized rows while keeping the original host rows untouched."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.norm = torch.nn.LayerNorm(WIDTH)

    def forward(self, rows: torch.Tensor, grid: Grid) -> torch.Tensor:
        single = rows.ndim == 2
        batch = rows.unsqueeze(0) if single else rows
        if (
            batch.ndim != 3
            or not batch.size(0)
            or batch.shape[1:] != (grid.n, WIDTH)
            or not batch.is_floating_point()
            or batch.device != self.norm.weight.device
            or self.norm.weight.dtype != torch.float32
        ):
            raise ValueError("expected full frozen merger rows on the FP32 head device")
        with torch.autocast(device_type=batch.device.type, enabled=False):
            x = self.norm(batch.detach().float())
            if self.kind == "local":
                x = torch.cat((x, x - local_mean(x, grid)), dim=-1)
            elif self.kind == "global":
                x = torch.cat((x, x - x.mean(dim=1, keepdim=True)), dim=-1)
            output = self.mlp(x).squeeze(-1)
        return output[0] if single else output
