from dataclasses import asdict

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn.functional import interpolate

from fad.geometry import ARMS, geometry, prepare, restore


@pytest.mark.parametrize(
    "size,expected",
    [
        ((1024, 1024), [(448, 448, 256), (672, 672, 576), (672, 672, 576),
                        (1008, 1008, 1296), (1008, 1008, 1296), (532, 532, 361), (1036, 1036, 1369)]),
        ((4224, 1056), [(896, 224, 256), (672, 672, 576), (1344, 336, 576),
                        (2016, 504, 1296), (2016, 504, 1296), (2128, 532, 1444), (4228, 1064, 5738)]),
    ],
)
def test_protocol_canvases(size, expected):
    for arm, dimensions in zip(ARMS, expected):
        meta = geometry(*size, arm)
        assert (meta.canvas_width, meta.canvas_height, meta.rows) == dimensions
        assert asdict(meta)["arm"] == arm
        assert meta.canvas_width == meta.effective_width + meta.pad_right
        assert meta.canvas_height == meta.effective_height + meta.pad_bottom


def test_fabric_and_odd_half_rounding():
    medium = geometry(2448, 2048, "M")
    high = geometry(2448, 2048, "H")
    assert (medium.canvas_width, medium.canvas_height, medium.rows) == (728, 616, 572)
    assert (high.canvas_width, high.canvas_height, high.rows) == (1092, 924, 1287)
    assert (medium.effective_width, medium.effective_height, medium.pad_bottom) == (728, 609, 7)
    half = geometry(9, 5, "Half")
    assert (half.effective_width, half.effective_height) == (5, 3)


def test_budget_breaks_exact_ratio_tie_by_area_then_width():
    # For source aspect 245:1, (245,1) is exact and in budget. For a much
    # thinner source the widest allowed lattice (256,1) should win.
    assert geometry(245, 1, "L").canvas_width == 245 * 28
    assert geometry(10_000, 1, "L").canvas_width == 256 * 28


def test_native_pixels_and_replicated_boundaries():
    pixels = np.arange(15 * 29 * 3, dtype=np.uint8).reshape(15, 29, 3)
    canvas, meta = prepare(pixels, "N")
    x = np.asarray(canvas)
    np.testing.assert_array_equal(x[:meta.height, :meta.width], pixels)
    np.testing.assert_array_equal(x[:15, 29:], np.repeat(pixels[:, -1:], 27, axis=1))
    np.testing.assert_array_equal(x[15:], np.repeat(x[14:15], 13, axis=0))
    np.testing.assert_allclose(meta.valid_fractions(14), np.array([[1, 1, 1 / 14, 0],
                                                                  [1 / 14, 1 / 14, 1 / 196, 0]]))
    np.testing.assert_allclose(meta.valid_fractions(28), np.array([[15 / 28, 15 / 784]]))


def test_two_resizes_use_effective_medium_and_square_geometry_is_identical():
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (157, 181, 3), dtype="uint8"))
    m, medium = prepare(image, "M")
    h, high = prepare(image, "H")
    u, up = prepare(image, "U")
    expected = m.crop((0, 0, medium.effective_width, medium.effective_height)).resize(
        (high.effective_width, high.effective_height), Image.Resampling.BICUBIC
    )
    assert (up.canvas_width, up.canvas_height, up.pad_right, up.pad_bottom) == (
        high.canvas_width, high.canvas_height, high.pad_right, high.pad_bottom
    )
    np.testing.assert_array_equal(np.asarray(u)[:up.effective_height, :up.effective_width], np.asarray(expected))
    assert not np.array_equal(u, h)
    square = image.crop((0, 0, 157, 157))
    np.testing.assert_array_equal(prepare(square, "S")[0], prepare(square, "M")[0])


def test_restore_patch_and_merger_preserve_axes_and_ignore_padding_scores():
    meta = geometry(29, 15, "N")
    patches = np.array([[0, 1, 2, 99], [3, 4, 5, 999]], dtype=np.float32)
    padded_reference = patches.copy()
    padded_reference[:, -1] = padded_reference[:, -2]
    expected = interpolate(
        torch.from_numpy(padded_reference)[None, None], size=(meta.canvas_height, meta.canvas_width),
        mode="bilinear", align_corners=False
    )[0, 0, :meta.height, :meta.width].numpy()
    observed = restore(patches, meta)
    assert observed.dtype == np.float32
    np.testing.assert_array_equal(observed, expected)
    assert observed[14, 0] > observed[0, 0]
    assert observed[0, 28] > observed[0, 0]
    merge = restore(np.full((1, 2), 0.75, np.float32), meta)
    np.testing.assert_allclose(merge, 0.75, atol=1e-7, rtol=0)


def test_restore_multistep_matches_independent_canvas_including_effective_crop():
    meta = geometry(121, 57, "Half")
    patches = np.arange(np.prod(meta.grid_shape(14)), dtype=np.float32).reshape(meta.grid_shape(14))
    valid_height = (meta.effective_height + 13) // 14
    valid_width = (meta.effective_width + 13) // 14
    canvas_grid = np.pad(
        patches[:valid_height, :valid_width],
        ((0, patches.shape[0] - valid_height), (0, patches.shape[1] - valid_width)), mode="edge",
    )
    canvas = interpolate(torch.tensor(canvas_grid)[None, None], scale_factor=14, mode="bilinear", align_corners=False)
    valid_crop = canvas[:, :, :meta.effective_height, :meta.effective_width]
    expected = interpolate(valid_crop, size=(meta.height, meta.width), mode="bilinear", align_corners=False)
    np.testing.assert_array_equal(restore(patches, meta), expected[0, 0].numpy())


@pytest.mark.parametrize("size,arm", [((1, 0), "L"), ((1.0, 1), "L"), ((2, 3), "bogus")])
def test_bad_geometries_rejected(size, arm):
    with pytest.raises(ValueError):
        geometry(*size, arm)


def test_bad_rgb_or_heatmaps_rejected():
    with pytest.raises(ValueError):
        prepare(Image.new("L", (23, 29)), "N")
    meta = geometry(29, 15, "N")
    with pytest.raises(ValueError):
        restore(np.zeros((5, 4)), meta)
    with pytest.raises(ValueError):
        restore(np.array([[0, np.nan]], np.float32), meta)
