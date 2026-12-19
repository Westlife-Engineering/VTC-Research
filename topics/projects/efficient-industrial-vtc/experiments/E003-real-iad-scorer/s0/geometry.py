"""Image-only Qwen2.5-VL grid alignment and exact mask-to-cell projection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


PATCH = 14
MERGE = 2
WIDTH = 3584
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


@dataclass(frozen=True)
class Grid:
    """Height and width in post-merger cells, in the visual tower's output order."""

    h: int
    w: int

    def __post_init__(self):
        if any(type(size) is not int or size < 1 for size in (self.h, self.w)):
            raise ValueError("grid height and width must be positive integers")

    @property
    def n(self):
        return self.h * self.w

    @property
    def pixels(self):
        """Height and width of the actual visual tensor input."""
        return self.h * PATCH * MERGE, self.w * PATCH * MERGE

    @classmethod
    def from_processor(cls, grid_thw: torch.Tensor, prepared_hw: tuple[int, int]):
        if grid_thw.shape != (1, 3) or grid_thw.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected one integer Qwen image_grid_thw row")
        t, h, w = grid_thw[0].tolist()
        if t != 1 or h % MERGE or w % MERGE:
            raise ValueError("only single images on a merge-aligned patch grid are supported")
        grid = cls(h // MERGE, w // MERGE)
        if grid.pixels != prepared_hw:
            raise ValueError("processor resized the prepared image or returned a transposed grid")
        return grid

    def window_order(self, *, device=None):
        """Window index for the pinned vision configuration (112px windows)."""
        side = 4
        return torch.tensor(
            [
                row * self.w + col
                for y in range(0, self.h, side)
                for x in range(0, self.w, side)
                for row in range(y, min(y + side, self.h))
                for col in range(x, min(x + side, self.w))
            ],
            device=device,
            dtype=torch.long,
        )


def validate_restore(
    grid: Grid, before: torch.Tensor, after: torch.Tensor, order: torch.Tensor
):
    """Verify the merger hook and public forward agree after exactly one inverse."""
    if (
        before.shape != (grid.n, WIDTH)
        or after.shape != before.shape
        or after.device != before.device
        or after.dtype != before.dtype
    ):
        raise ValueError("full merger row count or width disagrees with the processor grid")
    if order.dtype != torch.long or not torch.equal(order, grid.window_order(device=order.device)):
        raise ValueError("vision window order disagrees with the pinned grid")
    if not torch.equal(before.index_select(0, order.argsort().to(before.device)), after):
        raise ValueError("visual forward did not restore row-major merger output")


def _interval_mass(values: np.ndarray, cells: int) -> np.ndarray:
    """Integrated pixel mass per cell along the final axis, scaled by cells."""
    size = values.shape[-1]
    coordinates = np.arange(cells + 1, dtype=np.int64) * size
    start, fraction = np.divmod(coordinates, cells)
    initial = np.zeros((*values.shape[:-1], 1), dtype=np.int64)
    cumulative = np.concatenate((initial, values.cumsum(axis=-1, dtype=np.int64)), axis=-1)
    integral = cumulative[..., start] * cells + values[..., np.minimum(start, size - 1)] * fraction
    return np.diff(integral, axis=-1)


def project_mask(mask: np.ndarray, source_hw: tuple[int, int], grid: Grid) -> torch.Tensor:
    """Project the native mask through the exact full-frame resize used for the image.

    Pixel footprints crossing cell boundaries contribute to both cells. Integer area
    numerators avoid spurious positives at exact edges and preserve small defects.
    """
    if (
        len(source_hw) != 2
        or any(type(size) is not int or size < 1 for size in source_hw)
        or mask.dtype != np.bool_
        or mask.shape != source_hw
    ):
        raise ValueError("expected a nonempty binary mask in the original image raster")
    mass = _interval_mass(_interval_mass(mask, grid.w).T, grid.h).T
    h, w = source_hw
    coverage = mass.reshape(-1).astype(np.float64) / (h * w)
    return torch.from_numpy(coverage.astype(np.float32))
