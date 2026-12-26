"""CPU synthetic oracles. No model, image files, manifests or labels are used."""

from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest
from scipy.fft import dctn

from regrid import operators as op


def _case(h, w, pad=(0, 0)):
    rng = np.random.default_rng(197)
    rgb = rng.random((3, h, w), dtype=np.float32)
    vh, vw = (h + 13) // 14, (w + 13) // 14
    grid = rng.random((vh + pad[0], vw + pad[1]), dtype=np.float32) * 2
    valid = np.zeros(grid.shape, dtype=bool)
    valid[:vh, :vw] = True
    grid[~valid] = np.nan
    return grid, valid, rgb


def _oracle(raw, cue, join):
    """Small O(n^2) reference with explicit comparisons, row-major ties and Python sorting."""
    a, b = raw.ravel(), cue.ravel()

    def ranks(x):
        return [sum((x < t)) * 2 + sum(x == t) + 1 for t in x]

    model = ranks(a)
    primary = [u + v if join else v for u, v in zip(model, ranks(b))]
    order = sorted(range(len(a)), key=lambda i: (primary[i], a[i], i))
    out = np.empty_like(a)
    out[order] = sorted(a)
    return out.reshape(raw.shape), len(set(primary))


def test_schema_precision_full_histogram_partial_copy_and_repeatability():
    a, v, rgb = _case(61, 73, (1, 2))
    a[v] = np.floor(a[v] * 4) / 4
    a[0, :2] = [-0., 0.]
    a.setflags(write=False)
    v.setflags(write=False)
    rgb.setflags(write=False)
    maps, d = op.transform(a, v, rgb)
    again, same = op.transform(a, v, rgb)
    assert d == same
    assert (d["full"], d["partial"], d["valid"], d["invalid"]) == (20, 10, 30, 18)
    assert len(maps) == 9 and tuple(maps) == tuple(op.SPECS)
    assert set(op.SPECS["DctJoin"]["controls"]) == set(maps) - {"DctJoin"}
    assert all(type(val) in (int, float, bool) for val in d.values())
    json.dumps([op.SPECS, d], allow_nan=False)
    partial = v.copy()
    partial[:4, :5] = False
    for name, result in maps.items():
        assert set(op.SPECS[name]) == {"controls", "setup"}
        assert set(op.SPECS[name]["controls"]) <= set(maps) - {name}
        assert result.shape == a.shape and result.dtype == np.float32
        assert not any(np.shares_memory(result, z) for z in (a, rgb, v))
        assert np.isfinite(result).all() and not np.any(result[~v])
        np.testing.assert_array_equal(result.view(np.uint32), again[name].view(np.uint32))
        np.testing.assert_array_equal(result[partial].view(np.uint32), a[partial].view(np.uint32))
        np.testing.assert_array_equal(np.sort(result[v].view(np.uint32)), np.sort(a[v].view(np.uint32)))
        assert d[name+"_moved"] == np.count_nonzero(result[v] != a[v])
        assert d[name+"_levels"] == d["Raw_levels"]
        assert d[name+"_key_levels"] <= d["full"]
    np.testing.assert_array_equal(maps["Raw"][v].view(np.uint32), a[v].view(np.uint32))


def test_all_195_ac_modes_band_boundary_mask_shuffle_and_gradient_identity():
    # 196 cells, containing the constant and every orthonormal 2D DCT-II basis mode.
    i = np.arange(14)
    basis = np.cos(np.pi / 14 * i[:, None] * (i[None, :] + .5)) * np.sqrt(2./14)
    basis[0, :] = np.sqrt(1./14)
    tiles = .5 + np.einsum("ui,vj->uivj", basis, basis)
    rgb = np.stack([tiles.reshape(196, 196)] * 3).astype(np.float32)
    ac, high, shuffled, grad = op._energies(rgb)
    frequency = i[:, None] + i[None, :]
    expected = frequency >= 7
    random = np.zeros(196, dtype=bool)
    random[1:] = np.random.Generator(np.random.PCG64(42)).permutation(expected.ravel()[1:])
    assert random.sum() == expected.sum() == 168
    assert np.count_nonzero(random & expected.ravel()) == 142
    assert sha256(random.astype(np.uint8).tobytes()).hexdigest() == (
        "2e6edae5365f3b3ca5898407e1dada36fdb7a9dfb13ffa7b8ffc4b73e4a6f18e")
    for field in (ac, high, shuffled, grad):
        assert field.dtype == np.float32 and field[0, 0] == 0
    np.testing.assert_allclose(ac, frequency > 0, atol=2e-6)
    np.testing.assert_allclose(high, expected, atol=2e-6)
    np.testing.assert_allclose(shuffled, random.reshape(14, 14), atol=2e-6)
    eigenvalues = 4 * np.sin(np.pi * i / 28) ** 2
    np.testing.assert_allclose(grad, eigenvalues[:, None] + eigenvalues[None, :], atol=3e-6, rtol=2e-6)


@pytest.mark.parametrize("mask,index", [(op._HIGH, 1), (op._SHUFFLE, 2)])
def test_all_retained_mixtures_cannot_round_power_above_total(mask, index):
    rng = np.random.default_rng(71)
    coeff = rng.standard_normal((16, 16, 14, 14)) * mask
    blocks = op._DCT.T @ coeff @ op._DCT
    blocks /= np.abs(blocks).max(axis=(-2, -1), keepdims=True)
    y = (.5 + .5 * blocks).transpose(0, 2, 1, 3).reshape(224, 224)
    energies = op._energies(np.stack([y] * 3).astype(np.float32))
    assert (energies[index] <= energies[0]).all()
    np.testing.assert_allclose(energies[index], energies[0], rtol=1e-6)


def test_complete_pipeline_against_scipy_parseval_spatial_differences_and_z_neighborhood():
    a, v, rgb = _case(61, 73, (1, 2))
    maps, d = op.transform(a, v, rgb)
    y = np.einsum("i,ihw->hw", [.299, .587, .114], rgb.astype(np.float64))
    ac, high, shuffled, grad, smooth = np.zeros((5, 4, 5))
    for r, c in np.ndindex(4, 5):
        tile = y[14*r:14*r+14, 14*c:14*c+14]
        power = dctn(tile, type=2, norm="ortho", workers=1) ** 2
        ac[r, c] = ((tile-tile.mean())**2).sum()
        high[r, c] = power[op._HIGH].sum()
        shuffled[r, c] = power[op._SHUFFLE].sum()
        grad[r, c] = sum((np.diff(tile, axis=k)**2).sum() for k in (0, 1))
        smooth[r, c] = a[max(r-1, 0):r+2, max(c-1, 0):c+2].mean(dtype=np.float64)
    for measured, expected in zip(op._energies(rgb), (ac, high, shuffled, grad)):
        np.testing.assert_allclose(measured, expected, rtol=2e-6, atol=2e-6)
    raw = a[:4, :5]
    ratio = high / (ac + 1e-6)
    cues = dict(DctJoin=ratio, DctOnly=ratio, TotalJoin=ac, GradJoin=grad/(ac+1e-6),
                Smooth=smooth, Sharpen=2*raw-smooth, RotateJoin=ratio[::-1, ::-1],
                ShuffleJoin=shuffled/(ac+1e-6))
    for name, cue in cues.items():
        expected, levels = _oracle(raw, cue, name != "DctOnly")
        np.testing.assert_array_equal(maps[name][:4, :5], expected)
        assert d[name+"_key_levels"] == levels
    assert d["rotate_equal"] == 0
    assert not np.array_equal(maps["DctJoin"], maps["RotateJoin"])
    assert not np.array_equal(maps["DctJoin"], maps["DctOnly"])
    assert not np.array_equal(maps["DctJoin"], maps["ShuffleJoin"])


@pytest.mark.parametrize("join", [False, True])
def test_exhaustive_midrank_and_dual_tie_keys(join):
    for original, signal in product(product(range(3), repeat=3), repeat=2):
        raw = np.asarray(original, dtype=np.float32)
        cue = np.asarray(signal, dtype=np.float32)
        order, _, ranks = op._order(raw)
        result, levels = op._assign(raw[order], ranks, cue, join)
        expected, oracle_levels = _oracle(raw, cue, join)
        np.testing.assert_array_equal(result, expected)
        assert levels == oracle_levels


@pytest.mark.parametrize("h,w", [(1, 1), (13, 28), (29, 9), (14, 14), (16, 15)])
def test_zero_or_one_complete_patch_keeps_raw(h, w):
    grid, valid, rgb = _case(h, w, (1, 2))
    maps, diag = op.transform(grid, valid, rgb)
    assert diag["full"] == (h // 14) * (w // 14)
    for name, result in maps.items():
        assert diag[name+"_moved"] == 0
        np.testing.assert_array_equal(result, np.where(valid, grid, 0))


def test_constant_model_constant_rgb_and_distinct_block_constants_do_not_invent_ac():
    a, v, rgb = _case(42, 70)
    flat, _ = op.transform(np.full_like(a, .12345), v, rgb)
    for result in flat.values():
        np.testing.assert_array_equal(result, flat["Raw"])
    for color in (np.full_like(rgb, .371), np.repeat(np.repeat(rgb[:, :3, :5], 14, 1), 14, 2)):
        maps, d = op.transform(a, v, color)
        assert d["zero_ac"] == d["low_ac"] == d["full"] == d["rotate_equal"] == 15
        for name in maps.keys() - {"Smooth", "Sharpen"}:
            np.testing.assert_array_equal(maps[name], a)
        for energy in op._energies(color):
            assert not energy.any()


def test_invalid_fill_partial_pixels_and_strides_cannot_change_full_patch_evidence():
    grid, valid, rgb = _case(48, 77, (1, 3))
    expected, d = op.transform(grid, valid, rgb)
    assert d["rotate_equal"] == 1
    grid[~valid] = np.inf
    rgb[:, 42:, :] = 0
    rgb[:, :, 70:] = 1
    maps, again = op.transform(np.asfortranarray(grid), valid, np.asfortranarray(rgb))
    assert d == again
    for name, result in expected.items():
        np.testing.assert_array_equal(result, maps[name])
    partial = valid.copy()
    partial[:3, :5] = False
    grid[partial] = 2
    changed, _ = op.transform(grid, valid, rgb)
    for name in maps.keys() - {"Smooth", "Sharpen"}:
        np.testing.assert_array_equal(changed[name][:3, :5], maps[name][:3, :5])
        assert (changed[name][partial] == 2).all()


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf, -1., 2.001])
def test_malformed_numeric_inputs_rejected(bad):
    grid, valid, rgb = _case(16, 15)
    grid[1, 1] = bad
    with pytest.raises(ValueError):
        op.transform(grid, valid, rgb)
    grid[1, 1] = 1
    rgb[1, 5, 5] = bad
    with pytest.raises(ValueError):
        op.transform(grid, valid, rgb)


def test_dtype_shape_empty_and_effective_rectangle_checks():
    g, v, rgb = _case(30, 29, (1, 1))
    hole = v.copy()
    hole[1, 1], hole[3, 3] = False, True
    for args in [(g.astype(float), v, rgb), (g.ravel(), v.ravel(), rgb), (g, v.astype(np.uint8), rgb),
                 (g, v, rgb.astype(float)), (g, v, rgb[:2]), (g, v, rgb[:, :0]),
                 (g, v, rgb[:, :28]), (g, hole, rgb), (g, ~v, rgb), (g, v[:-1], rgb),
                 (g[:2], v[:2], rgb), (g, v, rgb.ravel()), (g, v, None)]:
        with pytest.raises(ValueError):
            op.transform(*args)
