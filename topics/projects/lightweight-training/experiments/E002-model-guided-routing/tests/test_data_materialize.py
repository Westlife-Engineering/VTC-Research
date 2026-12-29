"""Extraction re-verification, cell coverage, screening statistics and overlays on synthetic files."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from e002 import materialize


def scene(seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (1024, 1024, 3), dtype=np.uint8))


def pattern():
    """Four coloured blocks off any axis of symmetry."""
    canvas = np.full((256, 256, 3), 30, dtype=np.uint8)
    canvas[20:70, 150:230] = (220, 40, 40)
    canvas[120:200, 30:90] = (40, 200, 60)
    canvas[80:110, 100:140] = (240, 230, 40)
    canvas[210:250, 180:250] = (40, 80, 220)
    return Image.fromarray(canvas)


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class FakeOriginal:
    """One extracted JPEG and mask PNG under a root, with the catalog row that describes them."""

    def __init__(self, root, *, name="toy/OK/S0001/a.jpg", size=(1024, 1024), box=(100, 300, 50, 400), level=200):
        image, mask = root / "originals" / name, root / "originals" / (name[:-4] + ".png")
        image.parent.mkdir(parents=True, exist_ok=True)
        scene().save(image, quality=95)
        canvas = np.zeros((size[1], size[0]), dtype=np.uint8)
        y0, y1, x0, x1 = box
        canvas[y0:y1, x0:x1] = level
        Image.fromarray(canvas, "L").save(mask)
        with Image.open(image) as raster:
            rgb = raster.convert("RGB")
        self.row = dict(view_id=name, image_member=name, mask_member=name[:-4] + ".png",
                        source_sha256=file_digest(image), rgb_sha256=materialize.rgb_digest(rgb),
                        mask_sha256=file_digest(mask), mask_pixels=int(np.count_nonzero(canvas)))
        self.foreground, self.image, self.mask = canvas > 0, image, mask


class InspectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_accepts_a_faithful_extraction(self):
        fake = FakeOriginal(self.root)
        record, rgb, foreground = materialize.inspect(fake.row, self.root, 672)
        self.assertEqual((record["image"], record["mask"]), ("originals/toy/OK/S0001/a.jpg", "originals/toy/OK/S0001/a.png"))
        self.assertEqual((record["image_sha256"], record["rgb_sha256"], record["mask_sha256"]),
                         (fake.row["source_sha256"], fake.row["rgb_sha256"], fake.row["mask_sha256"]))
        self.assertEqual(materialize.rgb_digest(rgb), legacy_rgb_digest(rgb))
        self.assertEqual(int(np.count_nonzero(foreground)), fake.row["mask_pixels"])
        np.testing.assert_array_equal(foreground, fake.foreground)
        resized = rgb.resize((672, 672), Image.Resampling.BICUBIC)
        self.assertEqual(materialize.rgb_digest(resized), record["resized_sha256"])

    def test_rejects_a_changed_file(self):
        fake = FakeOriginal(self.root)
        payload = bytearray(fake.image.read_bytes())
        payload[-7] ^= 1
        fake.image.write_bytes(bytes(payload))
        with self.assertRaises(ValueError):
            materialize.inspect(fake.row, self.root, 672)

    def test_rejects_a_row_that_misdescribes_the_files(self):
        fake = FakeOriginal(self.root)
        for field, value in (("rgb_sha256", "0" * 64), ("mask_sha256", "0" * 64), ("source_sha256", "0" * 64),
                             ("mask_pixels", fake.row["mask_pixels"] + 1), ("mask_member", None)):
            with self.assertRaises(ValueError, msg=f"{field}={value}"):
                materialize.inspect(dict(fake.row, **{field: value}), self.root, 672)

    def test_rejects_wrong_geometry_or_encoding(self):
        small = FakeOriginal(self.root, name="small.jpg", size=(512, 512))
        with self.assertRaises(ValueError):
            materialize.inspect(small.row, self.root, 672)
        odd = FakeOriginal(self.root, name="odd.jpg")
        Image.open(odd.mask).convert("RGB").save(odd.mask)
        with self.assertRaises(ValueError):
            materialize.inspect(dict(odd.row, mask_sha256=file_digest(odd.mask)), self.root, 672)

    def test_a_normal_view_has_no_mask(self):
        fake = FakeOriginal(self.root)
        row = dict(fake.row, visibility="normal", mask_member=None, mask_sha256=None, mask_pixels=None)
        record, _, foreground = materialize.inspect(row, self.root, 672)
        self.assertEqual((record["mask"], record["mask_sha256"], foreground), (None, None, None))
        with self.assertRaises(ValueError):
            materialize.inspect(dict(row, mask_sha256=fake.row["mask_sha256"]), self.root, 672)


def legacy_rgb_digest(image):
    digest = sha256(f"{image.width}x{image.height}\n".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


class CoverageTests(unittest.TestCase):
    def test_full_and_empty_masks(self):
        self.assertEqual(materialize.cell_coverage(np.ones((1024, 1024), dtype=bool)), [[1.0] * 24] * 24)
        self.assertEqual(materialize.cell_coverage(np.zeros((1024, 1024), dtype=bool)), [[0.0] * 24] * 24)

    def test_cells_follow_native_cell_boundaries(self):
        foreground = np.zeros((1024, 1024), dtype=bool)
        foreground[256:384, 128:256] = True
        cells = materialize.cell_coverage(foreground)
        self.assertEqual(round(sum(map(sum, cells)), 6), 9.0)
        self.assertEqual({(r, c) for r in range(24) for c in range(24) if cells[r][c]},
                         {(r, c) for r in (6, 7, 8) for c in (3, 4, 5)})
        half = np.zeros((1024, 1024), dtype=bool)
        half[:640] = True
        self.assertEqual(round(sum(map(sum, materialize.cell_coverage(half))), 3), 360.0)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.base = pattern()

    def test_identical_images_are_near_duplicates(self):
        measures = materialize.comparison(self.base, self.base.copy())
        self.assertEqual(measures["mad"], 0.0)
        self.assertEqual(materialize.flags(measures), ["near-duplicate"])

    def test_translation_reports_the_move_that_aligns_the_second_image(self):
        moved = Image.fromarray(np.roll(np.asarray(self.base), (60, 120), axis=(0, 1)))
        measures = materialize.comparison(self.base, moved)
        self.assertEqual(measures["shift_native"], [-120, -60])
        self.assertEqual(measures["shift_cells"], [-2.81, -1.41])
        self.assertAlmostEqual(measures["ncc_aligned"], 1.0, places=5)
        self.assertIn("offset", materialize.flags(measures))
        self.assertNotIn("near-duplicate", materialize.flags(measures))
        back = materialize.comparison(moved, self.base)
        self.assertEqual(back["shift_native"], [120, 60])

    def test_a_small_jitter_is_not_an_offset(self):
        moved = Image.fromarray(np.roll(np.asarray(self.base), (12, 20), axis=(0, 1)))
        self.assertEqual(materialize.flags(materialize.comparison(self.base, moved)), [])

    def test_mirror_is_flagged(self):
        measures = materialize.comparison(self.base, self.base.transpose(Image.FLIP_LEFT_RIGHT))
        self.assertEqual(materialize.flags(measures), ["mirror-suspect", "flip-correlates-better"])

    def test_different_cameras_yield_only_the_difference(self):
        measures = materialize.comparison(self.base, self.base.copy(), same_camera=False)
        self.assertEqual(measures["mad"], 0.0)
        self.assertIsNone(measures["ncc"])
        self.assertEqual(materialize.flags(measures), ["near-duplicate"])
        self.assertEqual(materialize.flags(materialize.comparison(self.base, self.base.transpose(Image.FLIP_LEFT_RIGHT), False)), [])


class DrawingTests(unittest.TestCase):
    def test_grid_and_foreground_overlay(self):
        foreground = np.zeros((1024, 1024), dtype=bool)
        foreground[256:384, 128:256] = True
        plain = np.asarray(materialize.tile(scene(3), 672))
        marked = np.asarray(materialize.tile(scene(3), 672, foreground, note="defect"))
        self.assertEqual(marked.shape, (672, 672, 3))
        self.assertEqual(materialize.panel("title", [Image.fromarray(marked)] * 3).size, (2016, 702))
        red, green, blue = (int(marked[210, 126, index]) for index in range(3))
        self.assertGreater(red, 200)
        self.assertLess(max(green, blue), 60)
        np.testing.assert_array_equal(marked[610, 610], plain[610, 610])
        self.assertTrue((plain[336, :, 1] > 200).all() and (plain[:, 336, 2] > 200).all())


if __name__ == "__main__":
    unittest.main()
