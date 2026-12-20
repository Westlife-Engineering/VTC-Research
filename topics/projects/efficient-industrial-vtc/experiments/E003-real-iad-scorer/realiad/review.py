"""Check the production S0 mask projection and render auditable image/grid overlays."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from s0.capture import TRAIN_GRID, load_rasters
from s0.records import atomic_bytes, canonical, read_json, real_sources, sha_file


def thumbnail(image, mask, positive_cells):
    width, height = image.size
    contour_base = mask.resize(image.size, Image.Resampling.BOX).point(lambda x: 255 if x else 0)
    contour = contour_base.filter(ImageFilter.MaxFilter(5))
    outlined = Image.composite(Image.new("RGB", image.size, (249, 76, 72)), image, contour)
    titled = outlined.resize((240, 240), Image.Resampling.LANCZOS)

    grid = outlined.copy()
    grid_draw = ImageDraw.Draw(grid)
    tile = width // TRAIN_GRID.w
    for y, x in np.argwhere(positive_cells.reshape((TRAIN_GRID.h, TRAIN_GRID.w))):
        grid_draw.rectangle((x * tile, y * tile, (x + 1) * tile - 1, (y + 1) * tile - 1),
                            outline=(69, 232, 239), width=3)
    box = mask.getbbox()
    if box is not None:
        native_w, native_h = mask.size
        mx, my = (box[0] + box[2]) / (2 * native_w), (box[1] + box[3]) / (2 * native_h)
        extent = max(112, min(width, 3 * max((box[2] - box[0]) * width / native_w,
                                             (box[3] - box[1]) * height / native_h)))
        left = min(max(0, mx * width - extent / 2), width - extent)
        top = min(max(0, my * height - extent / 2), height - extent)
        grid = grid.crop((int(left), int(top), int(left + extent), int(top + extent)))
    return titled, grid.resize((240, 240), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()

    data = args.data.resolve(strict=True)
    lock = read_json(data / "lock.json", args.lock_sha256)
    sources = real_sources(data / "sources.json", lock["files"]["sources.json"], data)
    splits = read_json(data / "splits.json", lock["files"]["splits.json"])
    chosen_design = {}
    for key in splits["design"]:
        view = sources.manifest.require(key, "design")
        if view.visibility == "visible":
            chosen_design.setdefault(view.category, key)
    if set(chosen_design) != set(sources.manifest.training_categories):
        raise ValueError("design set does not cover all training categories with visible masks")

    rows, thumbnails = [], {}
    selections = (("train", splits["smoke"]), ("design", chosen_design.values()))
    for role, keys in selections:
        for key in keys:
            view = sources.manifest.require(key, role)
            image_path, mask_path = sources.originals(key, role)
            image, coverage = load_rasters(view, image_path, mask_path, TRAIN_GRID, release_png=True)
            if mask_path:
                with Image.open(mask_path) as native:
                    native_size = native.size
                    positive = np.asarray(native) > 0
                original = Image.fromarray(np.uint8(positive) * 255, mode="L")
                mask_pixels = int(positive.sum())
                expected = mask_pixels * TRAIN_GRID.n / (native_size[0] * native_size[1])
            else:
                original = None
                mask_pixels = 0
                expected = 0.0
            if not math.isclose(float(coverage.sum()), expected, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f"mask projection does not preserve foreground area: {key}")
            active = (coverage > 0).numpy()
            rows.append(dict(role=role, view_id=key, category=view.category, visibility=view.visibility,
                             native_positive_pixels=mask_pixels, positive_cells=int(active.sum())))
            tile_key = role, view.category
            if original is not None and tile_key not in thumbnails:
                thumbnails[tile_key] = (key, *thumbnail(image, original, active))

    overlay_sha256 = {}
    for role, sheet in (("train", "overlays-smoke.jpg"), ("design", "overlays-design.jpg")):
        tiles = [item for (tile_role, _), item in sorted(thumbnails.items()) if tile_role == role]
        columns, tile_width, tile_height = 3, 490, 262
        collage = Image.new("RGB", (columns * tile_width, math.ceil(len(tiles) / columns) * tile_height),
                            (18, 20, 22))
        draw = ImageDraw.Draw(collage)
        for index, (key, native, focus) in enumerate(tiles):
            x, y = index % columns * tile_width, index // columns * tile_height
            draw.text((x + 4, y + 3), key, fill=(244, 244, 244))
            collage.paste(native, (x + 4, y + 18))
            collage.paste(focus, (x + 248, y + 18))
        with BytesIO() as buffer:
            collage.save(buffer, format="JPEG", quality=88)
            atomic_bytes(data / sheet, buffer.getvalue())
        overlay_sha256[sheet] = sha_file(data / sheet)

    counts = {role: dict(Counter(row["visibility"] for row in rows if row["role"] == role))
              for role, _ in selections}
    result = dict(data_lock_sha256=args.lock_sha256, area_conservation=True, counts=counts,
                  overlays_sha256=overlay_sha256, views=rows)
    atomic_bytes(data / "geometry-review.json", canonical(result))
    print(f"checked {len(rows)} views with area conservation {counts}; geometry review "
          f"SHA-256 {sha_file(data / 'geometry-review.json')}")


if __name__ == "__main__":
    main()
