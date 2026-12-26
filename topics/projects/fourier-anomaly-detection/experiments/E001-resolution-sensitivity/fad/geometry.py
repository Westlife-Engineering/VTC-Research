"""Image canvases and original-coordinate score maps for E001."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Integral

import numpy as np
from PIL import Image


PATCH = 14
MERGE = 28
BUDGETS = {"L": 256, "M": 576, "H": 1296}
ARMS = ("L", "S", "M", "H", "U", "Half", "N")


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    arm: str
    canvas_width: int
    canvas_height: int
    effective_width: int
    effective_height: int
    pad_right: int
    pad_bottom: int
    scale_x: float
    scale_y: float
    rows: int

    def grid_shape(self, step: int) -> tuple[int, int]:
        if step not in (PATCH, MERGE):
            raise ValueError(f"Unsupported grid spacing: {step}")
        return self.canvas_height // step, self.canvas_width // step

    def valid_fractions(self, step: int) -> np.ndarray:
        """Fraction of each raster cell that intersects the effective rectangle."""
        h, w = self.grid_shape(step)
        xs = np.clip(self.effective_width - step * np.arange(w), 0, step)
        ys = np.clip(self.effective_height - step * np.arange(h), 0, step)
        return np.multiply.outer(ys, xs).astype(np.float32) / (step * step)


@lru_cache(maxsize=256)
def _budget_canvas(width: int, height: int, budget: int) -> tuple[int, int]:
    minimum = (95 * budget + 99) // 100

    def distance(u, v):
        ratio = Fraction(u * height, v * width)
        # Minimizing this exact rational is equivalent to minimizing abs(log(ratio)).
        return max(ratio, 1 / ratio), -u * v, u

    candidates = (
        (u, v) for u in range(1, budget + 1)
        for v in range((minimum + u - 1) // u, budget // u + 1)
    )
    u, v = min(candidates, key=lambda item: distance(*item))
    return MERGE * u, MERGE * v


def _half_up(numerator, denominator):
    return (2 * numerator + denominator) // (2 * denominator)


def geometry(width: int, height: int, arm: str) -> Geometry:
    """Resolve the §3 canvas for a decoded source size in width, height order."""
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (width, height)):
        raise ValueError("Source dimensions must be positive integers")
    if arm not in ARMS:
        raise ValueError(f"Unknown geometry arm: {arm}")

    width, height = int(width), int(height)
    if arm in BUDGETS or arm == "U":
        canvas_width, canvas_height = _budget_canvas(width, height, BUDGETS["H" if arm == "U" else arm])
        scale = min(Fraction(canvas_width, width), Fraction(canvas_height, height))
        effective_width = max(1, _half_up(width * scale.numerator, scale.denominator))
        effective_height = max(1, _half_up(height * scale.numerator, scale.denominator))
    elif arm == "S":
        canvas_width = canvas_height = effective_width = effective_height = 672
    else:
        effective_width, effective_height = (width, height) if arm == "N" else ((width + 1) // 2, (height + 1) // 2)
        canvas_width = ((effective_width + MERGE - 1) // MERGE) * MERGE
        canvas_height = ((effective_height + MERGE - 1) // MERGE) * MERGE

    return Geometry(
        width, height, arm, canvas_width, canvas_height, effective_width, effective_height,
        canvas_width - effective_width, canvas_height - effective_height,
        effective_width / width, effective_height / height, canvas_width * canvas_height // MERGE**2,
    )


def prepare(rgb: Image.Image | np.ndarray, arm: str) -> tuple[Image.Image, Geometry]:
    """Return the aligned model canvas without rotating source annotation coordinates."""
    if isinstance(rgb, np.ndarray):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB array shaped (height, width, 3)")
        rgb = Image.fromarray(rgb)
    if not isinstance(rgb, Image.Image) or rgb.mode != "RGB":
        raise ValueError("Expected a decoded RGB PIL image or uint8 RGB array")

    meta = geometry(*rgb.size, arm)
    if arm == "U":
        medium = geometry(*rgb.size, "M")
        rgb = rgb.resize((medium.effective_width, medium.effective_height), Image.Resampling.BICUBIC)

    effective = (meta.effective_width, meta.effective_height)
    if rgb.size != effective:
        rgb = rgb.resize(effective, Image.Resampling.BICUBIC)
    if meta.pad_bottom or meta.pad_right:
        pixels = np.pad(np.asarray(rgb), ((0, meta.pad_bottom), (0, meta.pad_right), (0, 0)), mode="edge")
        rgb = Image.fromarray(pixels)
    return rgb, meta


def restore(grid: np.ndarray, meta: Geometry) -> np.ndarray:
    """Interpolate cell centers with border extension, then map the crop to the source."""
    import torch
    from torch.nn.functional import interpolate

    grid = np.asarray(grid, dtype=np.float32)
    steps = [step for step in (PATCH, MERGE) if grid.shape == meta.grid_shape(step)]
    if len(steps) != 1 or not np.isfinite(grid).all():
        raise ValueError(f"Invalid finite score grid for {meta.arm}: {grid.shape}")
    step = steps[0]
    valid_height = (meta.effective_height + step - 1) // step
    valid_width = (meta.effective_width + step - 1) // step
    valid = grid[:valid_height, :valid_width]
    extended = np.pad(valid, ((0, grid.shape[0] - valid_height), (0, grid.shape[1] - valid_width)), mode="edge")
    x = torch.from_numpy(extended)[None, None]
    canvas = interpolate(x, size=(meta.canvas_height, meta.canvas_width), mode="bilinear", align_corners=False)
    crop = canvas[:, :, :meta.effective_height, :meta.effective_width]
    return interpolate(crop, size=(meta.height, meta.width), mode="bilinear", align_corners=False)[0, 0].numpy()
