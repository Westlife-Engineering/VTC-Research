"""Build S0 cache entries from reviewed original files and a frozen Qwen vision tower."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .geometry import Grid, MERGE, MODEL_REVISION, PATCH, WIDTH, project_mask, validate_restore
from .manifest import DATASET_REVISION, Manifest, View

TRAIN_GRID = Grid(24, 24)


@dataclass(frozen=True)
class CachedView:
    view_id: str
    source_sha256: str
    mask_sha256: str | None
    model_revision: str
    dataset_revision: str
    grid: Grid
    rows: torch.Tensor
    coverage: torch.Tensor

    def validate(self, expected: View, grid: Grid, *, check_rows: bool = True):
        if (
            (self.view_id, self.source_sha256, self.mask_sha256)
            != (expected.view_id, expected.source_sha256, expected.mask_sha256)
            or self.model_revision != MODEL_REVISION
            or self.dataset_revision != DATASET_REVISION
            or self.grid != grid
        ):
            raise ValueError("cache identity, frozen revision or input grid disagrees with manifest")
        if (
            self.rows.shape != (grid.n, WIDTH)
            or self.rows.dtype != torch.bfloat16
            or self.rows.requires_grad
            or self.rows.device.type != "cpu"
            or self.coverage.shape != (grid.n,)
            or self.coverage.dtype != torch.float32
            or self.coverage.device.type != "cpu"
            or self.coverage.requires_grad
            or (check_rows and not torch.isfinite(self.rows).all())
            or not torch.isfinite(self.coverage).all()
            or torch.any((self.coverage < 0) | (self.coverage > 1))
        ):
            raise ValueError("invalid frozen merger rows or mask coverage")
        if bool(self.coverage.any()) != (expected.visibility == "visible"):
            raise ValueError("mask coverage contradicts reviewed view-level visibility")


def _original(path: Path, sha256: str) -> Image.Image:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"source file hash mismatch: {path}")
    with Image.open(BytesIO(raw)) as image:
        if getattr(image, "n_frames", 1) != 1 or image.getexif().get(274, 1) != 1:
            raise ValueError("source raster needs an explicit single-frame orientation mapping")
        return image.copy()


def rgb_sha256(image: Image.Image) -> str:
    """Hash decoded RGB and its native dimensions, independently of container metadata."""
    if image.mode != "RGB":
        raise ValueError("decoded image fingerprint requires RGB")
    digest = hashlib.sha256(f"{image.width}x{image.height}\n".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def load_original_rgb(path: Path, view: View) -> Image.Image:
    image = _original(path, view.source_sha256).convert("RGB")
    if view.rgb_sha256 is not None and rgb_sha256(image) != view.rgb_sha256:
        raise ValueError(f"decoded RGB fingerprint mismatch: {view.view_id!r}")
    return image


def load_rasters(
    view: View, image_path: Path, mask_path: Path | None, grid: Grid, *, release_png=False
) -> tuple[Image.Image, torch.Tensor]:
    """Apply the E001 bicubic RGB resize; project mask footprints in the same geometry."""
    if view.visibility == "excluded":
        raise ValueError("excluded source image has no S0 target")
    image = load_original_rgb(image_path, view)
    h, w = image.height, image.width
    if (mask_path is None) != (view.mask_sha256 is None):
        raise ValueError("mask presence differs from the manifest")
    if mask_path is None:
        mask = np.zeros((h, w), dtype=bool)
    else:
        source = _original(mask_path, view.mask_sha256)
        raw = np.asarray(source)
        if source.mode not in {"1", "L"}:
            raise ValueError("expected a single-channel source mask")
        if release_png:
            # Tencent/AnomalyDetection_Real-IAD 98c28ff, EvalPixelAUC. The released
            # 1024px masks have interpolated edges, including values 1 through 254.
            if mask_path.suffix.lower() != ".png" or raw.shape != (1024, 1024):
                raise ValueError("expected the original 1024px Real-IAD PNG")
        elif not (np.isin(raw, [0, 1]).all() or np.isin(raw, [0, 255]).all()):
            raise ValueError("expected a single-channel binary source mask")
        mask = raw > 0
    if bool(mask.any()) != (view.visibility == "visible"):
        raise ValueError("original mask does not support the reviewed visibility label")
    ph, pw = grid.pixels
    return image.resize((pw, ph), Image.Resampling.BICUBIC), project_mask(mask, (h, w), grid)


@torch.no_grad()
def capture_view(
    manifest: Manifest,
    view_id: str,
    role: str,
    image_path: Path,
    mask_path: Path | None,
    *,
    visual: torch.nn.Module,
    image_processor,
    model_revision: str,
    device: torch.device,
    grid: Grid = TRAIN_GRID,
    release_png: bool = False,
) -> CachedView:
    """Cache full image-only vision output with a transient order check at the merger."""
    view = manifest.require(view_id, role)
    if (
        model_revision != MODEL_REVISION
        or visual.training
        or any(
            p.requires_grad or p.device != device or p.dtype != torch.bfloat16
            for p in visual.parameters()
        )
        or (visual.patch_size, visual.spatial_merge_size, visual.window_size) != (PATCH, MERGE, 112)
    ):
        raise ValueError("expected the pinned frozen Qwen2.5-VL BF16 vision tower")

    image, coverage = load_rasters(view, image_path, mask_path, grid, release_png=release_png)
    inputs = image_processor(images=[image], return_tensors="pt")
    thw = inputs["image_grid_thw"]
    if Grid.from_processor(thw, (image.height, image.width)) != grid:
        raise ValueError("processor grid changes the frozen image transform")
    pixels = inputs["pixel_values"]
    if pixels.shape != (grid.n * MERGE**2, 3 * 2 * PATCH**2) or not torch.isfinite(pixels).all():
        raise ValueError("malformed Qwen image processor patches")

    tapped = []

    def grab(_module, _args, output):
        tapped.append(output)

    handle = visual.merger.register_forward_hook(grab)
    try:
        after = visual(pixels.to(device=device, dtype=torch.bfloat16), thw.to(device))
    finally:
        handle.remove()
    if len(tapped) != 1:
        raise ValueError("expected exactly one unpruned vision merger")
    order, _ = visual.get_window_index(thw)
    validate_restore(grid, tapped[0], after, order)
    record = CachedView(
        view_id, view.source_sha256, view.mask_sha256, model_revision,
        manifest.dataset_revision, grid, after.cpu(), coverage,
    )
    record.validate(view, grid)
    return record
