"""Extract the selected originals through the frozen E003 materializer, re-verify, screen and draw them."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import EXP, REALIAD_DATA

LEGACY = EXP.parents[2] / "efficient-industrial-vtc/experiments/E003-real-iad-scorer"
NATIVE = (1024, 1024)
ANALYSIS = 4          # native pixels per gray analysis pixel
GRID = 24
QC = dict(near_duplicate_mad=1.5, near_duplicate_ncc=0.995, mirror_flip_ncc=0.8, mirror_forward_ncc=0.5,
          flip_margin=0.05, offset_cells=2.0, aligned_gain=0.05)
CELL = NATIVE[0] / GRID


def extract(view_ids, output: Path, lock_sha256: str, role: str) -> list[str]:
    """Run the frozen E003 materializer once for every ID. It rechecks the lock and each member hash."""
    command = [sys.executable, "-B", "-m", "realiad.materialize", "--data", str(REALIAD_DATA),
               "--lock-sha256", lock_sha256, "--role", role, "--output", str(output)]
    for view_id in sorted(view_ids):
        command += ["--view-id", view_id]
    done = subprocess.run(command, cwd=LEGACY, env=dict(os.environ, PYTHONPATH=str(LEGACY)),
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"realiad.materialize exited {done.returncode}:\n{done.stderr[-2000:]}")
    written = {record["view_id"]: (record["image"], record["mask"]) for record in map(json.loads, done.stdout.splitlines())}
    if set(written) != set(view_ids):
        raise ValueError("the materializer did not report every requested view")
    return command


def rgb_digest(image) -> str:
    digest = sha256(f"{image.width}x{image.height}\n".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def native(payload, kind):
    raster = Image.open(BytesIO(payload))
    if (raster.format != kind or raster.size != NATIVE or getattr(raster, "n_frames", 1) != 1
            or raster.getexif().get(274, 1) != 1):
        raster.close()
        raise ValueError(f"unexpected native {kind} geometry, orientation or frame count")
    return raster


def inspect(row, root: Path, edge: int):
    """Re-verify one extracted view under root/originals. Returns (record, RGB, foreground or None)."""
    originals = root / "originals"
    image = originals / row["image_member"]
    mask = originals / row["mask_member"] if row["mask_member"] else None
    payload = image.read_bytes()
    if sha256(payload).hexdigest() != row["source_sha256"]:
        raise ValueError(f"extracted image differs from the audit: {image}")
    with native(payload, "JPEG") as raster:
        rgb = raster.convert("RGB")
    if rgb_digest(rgb) != row["rgb_sha256"]:
        raise ValueError(f"decoded RGB changed since the audit: {row['view_id']}")
    small = rgb.resize((edge, edge), Image.Resampling.BICUBIC)
    record = dict(image=str(image.relative_to(root)), image_sha256=row["source_sha256"],
                  rgb_sha256=row["rgb_sha256"], resized_sha256=rgb_digest(small), mask=None, mask_sha256=None)
    foreground = None
    if mask is not None:
        payload = mask.read_bytes()
        if sha256(payload).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"extracted mask differs from the audit: {mask}")
        with native(payload, "PNG") as raster:
            if raster.mode not in {"1", "L"}:
                raise ValueError(f"unexpected native mask encoding: {row['view_id']}")
            foreground = np.asarray(raster) > 0
        if not row["mask_pixels"] or int(np.count_nonzero(foreground)) != row["mask_pixels"]:
            raise ValueError(f"native mask pixel count differs from the audit: {row['view_id']}")
        record |= dict(mask=str(mask.relative_to(root)), mask_sha256=row["mask_sha256"])
    elif row["mask_sha256"] is not None:
        raise ValueError(f"normal view carries a mask digest: {row['view_id']}")
    return record, rgb, foreground


def cell_coverage(foreground):
    """Foreground fraction per cell. 3x nearest upsampling makes 1024 divisible by 24 (E003 review)."""
    fine = np.repeat(np.repeat(foreground.astype(np.int64), 3, axis=0), 3, axis=1)
    side = fine.shape[0] // GRID
    sums = np.add.reduceat(np.add.reduceat(fine, np.arange(0, fine.shape[0], side), axis=0),
                           np.arange(0, fine.shape[1], side), axis=1)
    if int(sums.sum()) != fine.shape[0] // foreground.shape[0] * (fine.shape[1] // foreground.shape[1]) * int(np.count_nonzero(foreground)):
        raise ValueError("cell coverage does not conserve the foreground area")
    return [[round(float(value) / (side * side), 6) for value in line] for line in sums]


def _ncc(a, b):
    x, y = a - a.mean(), b - b.mean()
    scale = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum()) / scale if scale else float("nan")


def _offset(a, b):
    """(dx, dy) in analysis pixels that move b onto a, the phase-correlation peak, and the NCC after moving."""
    cross = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    response = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), s=a.shape)
    y, x = (int(value) for value in np.unravel_index(int(response.argmax()), response.shape))
    height, width = a.shape
    dy = y - height * (y > height // 2)
    dx = x - width * (x > width // 2)
    moved = np.roll(b, (dy, dx), axis=(0, 1))
    aligned = _ncc(a[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)],
                   moved[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)])
    return dx, dy, float(response.max()), aligned


def comparison(a, b, same_camera=True):
    """Near-duplicate statistics for two RGB originals; flip and translation only when the camera matches."""
    x, y = (np.asarray(image.convert("L").reduce(ANALYSIS), dtype=np.float32) for image in (a, b))
    measures = dict(mad=round(float(np.abs(x - y).mean()), 4))
    if not same_camera:
        return measures | dict(ncc=None, ncc_flip=None, shift_native=None, shift_cells=None, peak=None,
                             ncc_aligned=None)
    dx, dy, peak, aligned = _offset(x, y)
    return measures | dict(
        ncc=round(_ncc(x, y), 6), ncc_flip=round(_ncc(x, y[:, ::-1]), 6),
        shift_native=[dx * ANALYSIS, dy * ANALYSIS],
        shift_cells=[round(dx * ANALYSIS / CELL, 2), round(dy * ANALYSIS / CELL, 2)],
        peak=round(peak, 6), ncc_aligned=round(aligned, 6))


def flags(measures):
    """Near-duplicates are quarantined later; the mirror and offset flags are diagnostics only."""
    found = []
    if measures["mad"] <= QC["near_duplicate_mad"] and (
            measures["ncc"] is None or measures["ncc"] >= QC["near_duplicate_ncc"]):
        found.append("near-duplicate")
    if measures["ncc"] is None:
        return found
    if measures["ncc_flip"] >= QC["mirror_flip_ncc"] and measures["ncc"] <= QC["mirror_forward_ncc"]:
        found.append("mirror-suspect")
    if measures["ncc_flip"] >= measures["ncc"] + QC["flip_margin"]:
        found.append("flip-correlates-better")
    if (max(abs(value) for value in measures["shift_cells"]) >= QC["offset_cells"]
            and measures["ncc_aligned"] >= measures["ncc"] + QC["aligned_gain"]):
        found.append("offset")
    return found


def tile(rgb, edge, foreground=None, note=""):
    """One 672² view with the 24×24 grid. The foreground is thickened for display only."""
    small = rgb.resize((edge, edge), Image.Resampling.BICUBIC)
    base = small
    box = None
    if foreground is not None:
        area = Image.fromarray(foreground.astype(np.uint8) * 255).resize(
            (edge, edge), Image.Resampling.BILINEAR).point(lambda value: 255 if value else 0)
        wide = area.filter(ImageFilter.MaxFilter(9))
        amber, red = (Image.blend(small, Image.new("RGB", small.size, colour), alpha)
                      for colour, alpha in (((255, 140, 0), 0.45), ((255, 0, 0), 0.8)))
        base = Image.composite(amber, small, wide)
        base = Image.composite(red, base, area)
        box = area.getbbox()
    layer = Image.new("RGBA", (edge, edge), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    step = edge // GRID
    for index in range(1, GRID):
        draw.line([(index * step, 0), (index * step, edge)], fill=(255, 255, 0, 110))
        draw.line([(0, index * step), (edge, index * step)], fill=(255, 255, 0, 110))
    draw.line([(edge // 2, 0), (edge // 2, edge)], fill=(0, 255, 255, 230), width=2)
    draw.line([(0, edge // 2), (edge, edge // 2)], fill=(0, 255, 255, 230), width=2)
    if box:
        left, top, right, bottom = (value + sign * 12 for value, sign in zip(box, (-1, -1, 1, 1)))
        draw.rectangle([max(0, left), max(0, top), min(edge - 1, right), min(edge - 1, bottom)],
                       outline=(255, 255, 255, 255), width=2)
    image = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
    draw = ImageDraw.Draw(image)
    if note:
        draw.rectangle([0, 0, edge, 24], fill=(0, 0, 0))
        draw.text((6, 4), note, fill=(255, 255, 255), font=ImageFont.load_default(size=16))
    return image


def panel(title, tiles, edge=672, head=30):
    """One row of labelled tiles under a shared title."""
    sheet = Image.new("RGB", (len(tiles) * edge, edge + head), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(255, 255, 255), font=ImageFont.load_default(size=18))
    for index, image in enumerate(tiles):
        sheet.paste(image, (index * edge, head))
    return sheet
