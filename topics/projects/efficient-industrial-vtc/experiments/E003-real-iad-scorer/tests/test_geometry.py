from fractions import Fraction
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import torch
from torch import nn

from s0.capture import capture_view, load_original_rgb, load_rasters, rgb_sha256
from s0.geometry import Grid, MODEL_REVISION, WIDTH, project_mask, validate_restore
from s0.manifest import DATASET_REVISION, Manifest, View


def reference_projection(mask, grid):
    h, w = mask.shape
    cells = []
    for row in range(grid.h):
        top, bottom = Fraction(row * h, grid.h), Fraction((row + 1) * h, grid.h)
        for col in range(grid.w):
            left, right = Fraction(col * w, grid.w), Fraction((col + 1) * w, grid.w)
            area = 0
            for y, x in np.argwhere(mask).tolist():
                overlap_y = max(0, min(bottom, y + 1) - max(top, y))
                overlap_x = max(0, min(right, x + 1) - max(left, x))
                area += overlap_y * overlap_x
            cells.append(float(area / ((bottom - top) * (right - left))))
    return torch.tensor(cells)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_png(path, pixels):
    Image.fromarray(pixels).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class VisionStub(nn.Module):
    patch_size = 14
    spatial_merge_size = 2
    window_size = 112

    def __init__(self, grid):
        super().__init__()
        self.merger = nn.Identity()
        self.grid = grid
        self.restore = True

    def get_window_index(self, _):
        return self.grid.window_order(), []

    def forward(self, pixels, thw):
        rows = torch.arange(self.grid.n, dtype=pixels.dtype).view(-1, 1).expand(-1, WIDTH)
        order, _ = self.get_window_index(thw)
        output = self.merger(rows[order])
        return output[order.argsort()] if self.restore else output


class GeometryTests(unittest.TestCase):
    def test_fractional_projection_conserves_area_and_positive_support(self):
        for height, width, gh, gw in ((5, 7, 2, 3), (2, 3, 5, 4), (4, 6, 2, 3), (3, 7, 1, 1)):
            with self.subTest(shape=(height, width, gh, gw)):
                mask = np.zeros((height, width), dtype=bool)
                mask[0, -1] = True
                mask[-1, 0] = True
                mask[height // 2, width // 2] = True
                grid = Grid(gh, gw)
                cover = project_mask(mask, mask.shape, grid)
                oracle = reference_projection(mask, grid)
                torch.testing.assert_close(cover, oracle, rtol=0, atol=0)
                self.assertEqual((cover > 0).tolist(), (oracle > 0).tolist())
                self.assertAlmostEqual(float(cover.mean()), float(mask.mean()))

    def test_small_source_defect_crosses_four_cells_and_aligned_boundary_does_not(self):
        mask = np.zeros((1025, 1025), dtype=bool)
        mask[512, 512] = True
        cover = project_mask(mask, mask.shape, Grid(24, 24))
        self.assertEqual((cover > 0).nonzero().flatten().tolist(), [275, 276, 299, 300])
        aligned = np.zeros((1024, 1024), dtype=bool)
        aligned[511, 511] = True
        self.assertEqual(
            (project_mask(aligned, aligned.shape, Grid(24, 24)) > 0).nonzero().flatten().tolist(),
            [275],
        )

    def test_geometric_label_can_remain_when_bicubic_removes_pixel_contrast(self):
        blank = np.full((1024, 1024, 3), 127, dtype=np.uint8)
        changed = blank.copy()
        changed[100, 201] += 1
        resized = [
            np.asarray(Image.fromarray(raster).resize((672, 672), Image.Resampling.BICUBIC))
            for raster in (blank, changed)
        ]
        np.testing.assert_array_equal(*resized)
        mask = np.any(blank != changed, axis=-1)
        self.assertEqual((project_mask(mask, mask.shape, Grid(24, 24)) > 0).nonzero().flatten().tolist(), [52])

    def test_reject_invalid_geometry(self):
        mask = np.ones((5, 6), dtype=bool)
        for invalid, source in ((mask, (6, 5)), (mask.astype(np.uint8), (5, 6))):
            with self.assertRaises(ValueError):
                project_mask(invalid, source, Grid(2, 2))
        for value in ([[2, 8, 12]], [[1, 7, 12]], [[1, 12, 8]], [[1, 8, 12], [1, 8, 12]]):
            with self.assertRaises(ValueError):
                Grid.from_processor(torch.tensor(value), (112, 168))
        with self.assertRaises(ValueError):
            Grid.from_processor(torch.tensor([[1., 8., 12.]]), (112, 168))

    def test_actual_processor_2x2_patch_order(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

        grid = Grid(2, 3)
        patch_values = np.arange(4 * 6, dtype=np.uint8).reshape(4, 6)
        raster = patch_values.repeat(14, axis=0).repeat(14, axis=1)[..., None].repeat(3, axis=2)
        processor = Qwen2VLImageProcessor(do_normalize=False, do_rescale=False)
        output = processor(images=[Image.fromarray(raster)], return_tensors="pt")
        self.assertEqual(Grid.from_processor(output.image_grid_thw, raster.shape[:2]), grid)
        expected = [patch_values[y + i, x + j] for y in (0, 2) for x in (0, 2, 4)
                    for i in (0, 1) for j in (0, 1)]
        self.assertEqual(output.pixel_values[:, 0].tolist(), expected)
        self.assertTrue(torch.equal(output.pixel_values, output.pixel_values[:, :1].expand(-1, 1176)))

    def test_window_order_agrees_with_installed_qwen(self):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        vision_geometry = SimpleNamespace(
            window_size=112, spatial_merge_size=2, spatial_merge_unit=4, patch_size=14
        )
        for h, w in ((1, 1), (4, 8), (5, 6), (24, 24), (37, 37)):
            with self.subTest(grid=(h, w)):
                grid = Grid(h, w)
                order, _ = Qwen2_5_VisionTransformerPretrainedModel.get_window_index(
                    vision_geometry, torch.tensor([[1, 2 * h, 2 * w]])
                )
                self.assertTrue(torch.equal(order, grid.window_order()))

    def test_window_restore_partial_rectangles(self):
        grid = Grid(5, 6)
        after = torch.arange(grid.n).view(-1, 1).expand(-1, WIDTH)
        order = torch.tensor([0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21,
                              4, 5, 10, 11, 16, 17, 22, 23, 24, 25, 26, 27, 28, 29])
        before = after[order]
        validate_restore(grid, before, after, order)
        for first, second, permutation in (
            (before, before, order),
            (before, after, torch.arange(grid.n)),
            (before, after[:, :-1], order),
            (before[:-1], after, order),
        ):
            with self.assertRaises(ValueError):
                validate_restore(grid, first, second, permutation)

    def test_hashed_raster_and_frozen_capture(self):
        grid = Grid(5, 6)
        with TemporaryDirectory() as tmp:
            image, mask = Path(tmp) / "image.png", Path(tmp) / "mask.png"
            source_sha = write_png(image, np.zeros((9, 11, 3), dtype=np.uint8))
            defect = np.zeros((9, 11), dtype=np.uint8)
            defect[2, 7] = 255
            mask_sha = write_png(mask, defect)
            view = View("v", "object", "A", "train", source_sha, "visible", "review-v", mask_sha)
            held = View("h", "held", "B", "held-out", digest("h"), "normal", "review-h")
            manifest = Manifest(
                [view, held], dataset_revision=DATASET_REVISION,
                training_categories=["A"], held_out=["B"],
            )

            def processor(*, images, return_tensors):
                self.assertEqual(images[0].size, grid.pixels[::-1])
                self.assertEqual(return_tensors, "pt")
                return {
                    "image_grid_thw": torch.tensor([[1, 2 * grid.h, 2 * grid.w]]),
                    "pixel_values": torch.zeros((grid.n * 4, 1176)),
                }

            visual = VisionStub(grid).eval()
            args = dict(
                visual=visual, image_processor=processor, model_revision=MODEL_REVISION,
                device=torch.device("cpu"), grid=grid,
            )
            record = capture_view(manifest, "v", "train", image, mask, **args)
            torch.testing.assert_close(record.rows[:, 0].float(), torch.arange(grid.n).float())
            torch.testing.assert_close(
                record.coverage, project_mask(defect > 0, defect.shape, grid), rtol=0, atol=0
            )
            self.assertFalse(record.rows.requires_grad)
            self.assertFalse(visual.merger._forward_hooks)

            with self.assertRaisesRegex(ValueError, "unavailable"):
                capture_view(manifest, "h", "train", image, mask, **args)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_rasters(view, mask, mask, grid)
            with self.assertRaisesRegex(ValueError, "mask presence"):
                load_rasters(view, image, None, grid)
            visual.restore = False
            with self.assertRaisesRegex(ValueError, "row-major"):
                capture_view(manifest, "v", "train", image, mask, **args)
            self.assertFalse(visual.merger._forward_hooks)
            visual.train()
            with self.assertRaisesRegex(ValueError, "frozen"):
                capture_view(manifest, "v", "train", image, mask, **args)

    def test_rgb_fingerprint_survives_lossless_container_reencoding(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            pixels = Image.fromarray(np.full((3, 7, 3), 17, dtype=np.uint8))
            meta = PngInfo()
            meta.add_text("author", "unit-test")
            pixels.save(a)
            pixels.save(b, pnginfo=meta)
            raw = hashlib.sha256(a.read_bytes()).hexdigest(), hashlib.sha256(b.read_bytes()).hexdigest()
            self.assertNotEqual(*raw)
            fingerprints = []
            for i, path in enumerate((a, b)):
                view = View(
                    str(i), str(i), "A", "train", raw[i], "normal", "review",
                    rgb_sha256=rgb_sha256(pixels),
                )
                self.assertEqual(rgb_sha256(load_original_rgb(path, view)), view.rgb_sha256)
                fingerprints.append(view.rgb_sha256)
            self.assertEqual(*fingerprints)
            bad = View("v", "o", "A", "train", raw[0], "normal", "review", rgb_sha256=digest("wrong"))
            with self.assertRaisesRegex(ValueError, "RGB fingerprint mismatch"):
                load_original_rgb(a, bad)

    def test_raster_rejects_nonbinary_empty_visible_and_size_mismatch(self):
        with TemporaryDirectory() as tmp:
            image, mask = Path(tmp) / "image.png", Path(tmp) / "mask.png"
            source_sha = write_png(image, np.zeros((2, 3, 3), dtype=np.uint8))
            for values in (
                np.zeros((2, 3), dtype=np.uint8), np.full((2, 3), 7, dtype=np.uint8),
                np.ones((3, 2), dtype=np.uint8),
            ):
                sha = write_png(mask, values)
                view = View("v", "object", "A", "train", source_sha, "visible", "review-v", sha)
                with self.assertRaises(ValueError):
                    load_rasters(view, image, mask, Grid(1, 1))
            for state in ("normal", "invisible"):
                view = View("v", "object", "A", "train", source_sha, state, "review-v")
                _, coverage = load_rasters(view, image, None, Grid(1, 1))
                self.assertEqual(coverage.tolist(), [0.0])
