"""CPU-only tests of the 16-group crossing hypothesis. No experiment inputs or model code."""

from itertools import combinations
import json

import numpy as np
import pytest
from scipy.fft import dctn, idctn
import torch

from redistribution import crossing as cr
from signalops.spectral import Spectral, _dct_power


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _image(rgb):
    return Spectral(torch.tensor(rgb, dtype=torch.float32, device="cpu"))


def _random(n, hw=(31, 43), seed=196):
    rng = np.random.default_rng(seed)
    return [_image(rng.random((3, *hw), dtype=np.float32)) for _ in range(n)]


def _reference_features(image):
    """Independent native slicing, orthogonal DCT, spatial differences and dense tail masks."""
    rgb = image.rgb.numpy().astype(np.float64)
    y = np.einsum("chw,c->hw", rgb, [.299, .587, .114])
    h, w = y.shape
    starts = [(i, j) for i in range(0, max(1, h-8), 8) for j in range(0, max(1, w-8), 8)]
    padded = np.pad(y, ((0, 16), (0, 16)), mode="reflect")
    blocks = np.stack([padded[i:i+16, j:j+16] for i, j in starts])
    blocks -= blocks.mean(axis=(1, 2), keepdims=True)
    energy = dctn(blocks, axes=(1, 2), norm="ortho")**2
    u, v = np.indices((16, 16))
    high = energy[:, u+v >= 8].sum(1)
    total = (blocks**2).sum((1, 2))
    dx = np.diff(blocks, axis=2)
    dy = np.diff(blocks, axis=1)
    gradient = (dx**2).sum((1, 2)) + (dy**2).sum((1, 2))
    lap = np.zeros_like(blocks)
    lap[:, :, 1:] += dx
    lap[:, :, :-1] -= dx
    lap[:, 1:, :] += dy
    lap[:, :-1, :] -= dy
    scalar = np.stack([total, gradient, high, (lap**2).sum((1, 2))], axis=-1)
    lam = np.round(4 - 2*np.cos(np.pi*u/16) - 2*np.cos(np.pi*v/16), 12).ravel()[1:]
    levels = np.unique(lam)[::-1]
    permutation = np.random.Generator(np.random.PCG64(42)).permutation(255)
    tails = [energy.reshape(len(starts), -1)[:, 1:] @ (l[:, None] >= levels)
             for l in (lam, lam[permutation])]
    return scalar, *tails, levels, starts


def _oracle(query, refs):
    """Brute-force matching, literal tail integrals, explicit pairs and overlap accumulation."""
    scalar, curves, permuted, levels, starts = _reference_features(query)
    width = levels - np.r_[levels[1:], 0.]
    inputs = [_reference_features(ref) for ref in refs]
    indices, selected = [], []
    for stats, original, shuffled, _, _ in inputs:
        delta = np.log(scalar[:, None, :2]+1e-6) - np.log(stats[None, :, :2]+1e-6)
        idx = np.square(delta).sum(2).argmin(1)
        indices.append(idx)
        selected.append((stats[idx], original[idx], shuffled[idx]))

    def distance(a, b):
        delta = np.abs(a[1]-b[1]) @ width
        d = delta - np.abs((a[1]-b[1]) @ width)
        irregular = np.abs(a[2]-b[2]) @ width - np.abs((a[2]-b[2]) @ width)
        return np.stack([d, delta, d, irregular, *np.abs(a[0]-b[0]).T])

    q = np.mean([distance((scalar, curves, permuted), r) for r in selected], axis=0)
    baseline = np.mean([distance(a, b) for a, b in combinations(selected, 2)], axis=0)
    baseline[2] = 0
    z = q - baseline
    h, w = query.rgb.shape[1:]
    response = np.zeros((8, h+16, w+16))
    multiplicity = np.zeros_like(response[0])
    for p, (i, j) in enumerate(starts):
        response[:, i:i+16, j:j+16] += z[:, p, None, None].clip(min=0)
        multiplicity[i:i+16, j:j+16] += 1
    return response[:, :h, :w]/multiplicity[:h, :w], q, baseline, z, indices


def test_registry_is_serializable_and_pack_controls_are_closed():
    names = ["K16x"+op for op in ("Cross", "Raw", "Uncentered", "Scramble", "T", "D", "H", "Laplacian")]
    assert list(cr.SPECS) == names
    assert cr.PACKS == {names[0]: names[:4], names[4]: names[4:]}
    assert cr.SPECS[names[0]]["controls"] == names[1:]
    assert all(spec["k"] == 16 and spec["setup"]["position"] == "GlobalTD" for spec in cr.SPECS.values())
    assert cr._PERM_SHA == "f5e768c3ebcff70746e51bcea38fadec53c2476f491ac2ad595b041a10a63805"
    assert cr.STEPS == 128
    json.dumps(cr.SPECS, allow_nan=False)


@pytest.mark.parametrize("shape", [(1, 1), (1, 23), (5, 7), (16, 16), (31, 44), (51, 83)])
def test_energy_equals_spatial_quantities_and_cumulative_bands(shape):
    query, = _random(1, shape)
    hw, stats, tail, scramble = cr.prepare(query)
    assert hw.tolist() == list(shape) and hw.dtype == torch.int64
    assert all(t.device.type == "cpu" and t.dtype == torch.float32 for t in (stats, tail, scramble))
    reference, normal, shuffled, levels, _ = _reference_features(query)
    np.testing.assert_allclose(stats.numpy(), reference, atol=2e-5, rtol=4e-6)
    np.testing.assert_allclose(tail.numpy(), normal, atol=2e-5, rtol=4e-6)
    np.testing.assert_allclose(scramble.numpy(), shuffled, atol=2e-5, rtol=4e-6)
    np.testing.assert_allclose(tail.numpy() @ (levels-np.r_[levels[1:], 0]), reference[:, 1],
                               atol=3e-5, rtol=4e-6)
    high, total = _dct_power(query.y, 16)
    assert torch.equal(stats[:, 2], high.ravel()) and torch.equal(stats[:, 0], total.ravel())


@pytest.mark.parametrize("k", [15, 16])
def test_maps_and_signed_scores_against_independent_window_oracle(k):
    query, *refs = _random(k+1)
    bank = list(map(cr.prepare, refs))
    expected, q, baseline, z, indices = _oracle(query, refs)
    selection, _, _ = cr._match(cr.prepare(query)[1], bank, audit=True)
    np.testing.assert_array_equal(selection.numpy(), indices)
    for names in cr.PACKS.values():
        maps, diag = cr.compute(names, query, bank)
        assert diag["references"] == k and diag["matches"] == k*diag["windows"]
        assert 0 <= diag["bracketed_windows"] <= diag["windows"]
        assert diag["distinct_matches"] == sum(len(np.unique(row)) for row in indices)
        for name in names:
            j = list(cr.SPECS).index(name)
            np.testing.assert_allclose(maps[name].numpy(), expected[j], atol=2e-4, rtol=2e-4)
            for key, values in (("q_mean", q), ("null_mean", baseline), ("z_mean", z), ("z_abs_mean", abs(z))):
                assert diag[name+"_"+key] == pytest.approx(values[j].mean(), abs=2e-4, rel=2e-4)
            assert diag[name+"_top_z_mean"] == pytest.approx(z[j].max(), abs=2e-4)
        json.dumps(diag, allow_nan=False)


def test_tree_is_exact_for_duplicate_or_tied_points_and_near_ties():
    # First candidate is farther by one ulp in squared distance. The roots round to the same value.
    far = np.array([1., 1.7e-8])
    assert np.sqrt(far @ far) == 1. and far @ far > 1.
    selected, _, tied = cr._nearest(np.zeros((1, 2)), np.array([far, [1., 0.]]))
    assert selected[0] == 1 and not tied[0]
    rng = np.random.default_rng(112)
    points = rng.integers(-8, 9, (400, 2)).astype(np.float64)
    q = rng.integers(-20, 21, (502, 2)) / 2.
    for ref in (points, points[:1], np.zeros_like(points), points[::-1], points+1e-14):
        chosen, distance, tied = cr._nearest(q, ref)
        costs = np.square(q[:, None]-ref[None]).sum(2)
        best = costs.min(axis=1)
        np.testing.assert_array_equal(chosen, costs.argmin(axis=1))
        np.testing.assert_array_equal(distance, np.sqrt(best))
        np.testing.assert_array_equal(tied, (costs == best[:, None]).sum(axis=1) > 1)


@pytest.mark.parametrize("k", [15, 16])
def test_constant_images_deduplicate_to_first_window(k):
    images = [_image(np.full((3, 32, 42), i/17.)) for i in range(k+1)]
    bank = list(map(cr.prepare, images[1:]))
    for names in cr.PACKS.values():
        maps, d = cr.compute(names, images[0], bank)
        assert all(not a.any() for a in maps.values())
        assert d["low_query_windows"] == d["zero_query_windows"] == d["bracketed_windows"] == d["windows"]
        assert d["low_reference_pairs"] == d["exact_matches"] == d["tied_matches"] == d["matches"]
        assert d["distinct_matches"] == k and d["match_max"] == 0
        assert all(d[m+"_z_match_corr"] is None and d[m+"_positive_windows"] == 0 for m in names)
        assert all(d[m+"_top_bracketed_fraction"] == pytest.approx(1) for m in names)
        json.dumps(d, allow_nan=False)


def test_equal_t_and_d_can_still_cross():
    def image(modes):
        coeff = np.zeros((16, 16))
        coeff[modes, 0] = 1/np.sqrt(len(modes))
        return _image(np.stack([.5 + idctn(coeff, norm="ortho")]*3))
    query = image([8])
    refs = [cr.prepare(image([1, 15]))]*16
    maps = {}
    for names in cr.PACKS.values():
        maps.update(cr.compute(names, query, refs)[0])
    c = np.cos(np.pi/16)
    for op, expected in (("Cross", 2*c), ("Raw", 2*c), ("Uncentered", 2*c),
                         ("T", 0.), ("D", 0.), ("H", .5), ("Laplacian", 4*c*c)):
        np.testing.assert_allclose(maps["K16x"+op].numpy(), expected, atol=1e-5)


def test_small_crossing_survives_where_naive_fp32_subtraction_loses_it():
    _, _, widths, groups, _ = cr._constants(torch.device("cpu"))
    energy = torch.zeros(2, 16, 16)
    energy[0, 15, 15] = 1e-9
    energy[1, 14, 15] = 1.
    tails = cr._tail(energy, groups)
    delta = (tails[0] - tails[1])[None, None]
    naive = (delta.abs() * widths).sum() - (delta * widths).sum().abs()
    assert naive == 0
    stable = cr._curve_means(delta, widths, {"Cross"})["Cross"]
    assert float(stable) == pytest.approx(2e-9*float(widths[0]), rel=1e-6, abs=0.)


def test_gain_only_changes_energy_but_has_no_crossing():
    query, = _random(1, (16, 16))
    bank = [cr.prepare(Spectral(query.rgb * gain)) for gain in [.25, .5]*8]
    maps, _ = cr.compute(cr.PACKS["K16xCross"], query, bank)
    for key in ("K16xCross", "K16xScramble", "K16xUncentered"):
        assert not maps[key].any()
    assert maps["K16xRaw"].min() > 0


@pytest.mark.parametrize("k", [15, 16])
def test_pack_reordering_timed_and_chunked_single_methods_are_identical(k, monkeypatch):
    query, *refs = _random(k+1, (55, 73), seed=36)
    model = [cr.prepare(ref) for ref in refs]
    frozen = [[t.clone() for t in row] for row in model]
    original = {}
    for pack in cr.PACKS.values():
        maps, diagnostic = cr.compute(pack, query, model)
        reverse, again = cr.compute(pack[::-1], query, model)
        assert again == diagnostic and list(reverse) == pack[::-1]
        assert all(torch.equal(v, reverse[name]) for name, v in maps.items())
        original.update(maps)
    monkeypatch.setattr(cr, "CHUNK", 7)
    mixed, _ = cr.compute(list(cr.SPECS)[:5], query, model)
    assert all(torch.equal(v, original[m]) for m, v in mixed.items())
    for m, joint in original.items():
        single, _ = cr.compute([m], Spectral(query.rgb.clone()), model, audit=False)
        assert torch.equal(single[m], joint)
        assert joint.is_contiguous() and torch.isfinite(joint).all() and joint.min() >= 0
    assert all(torch.equal(a, b) for row, copy in zip(model, frozen) for a, b in zip(row, copy))


def test_fractional_quota_and_missing_correlations():
    score = np.r_[9., 7., 7., np.zeros(147)]
    np.testing.assert_allclose(cr._top_fraction(score), [2/3, 1/6, 1/6, *([0.]*147)])
    top = cr._top_fraction(np.ones(149))
    np.testing.assert_allclose(top, np.full(149, 1/149))
    z = np.array([1., 2., 3.])
    d = cr._diagnostics(z, z*0, z, z[::-1], np.array([True, True, False]))
    assert d["z_match_corr"] == -1 and d["top_match_mean"] == 1 and d["top_bracketed_fraction"] == 0
    d = cr._diagnostics(z*0, z, -z, np.zeros(3), np.zeros(3, bool))
    assert d["top_z_mean"] == -2 and d["z_match_corr"] is None and d["positive_windows"] == 0


def test_invalid_names_group_count_and_reference_shapes_rejected():
    query, = _random(1)
    row = cr.prepare(query)
    key = "K16xCross"
    for invalid in ([], [key, key], ["bad"], list(cr.SPECS)[:6]):
        with pytest.raises(ValueError, match="names"):
            cr.compute(invalid, query, [row]*16)
    for k in (0, 1, 14, 17):
        with pytest.raises(ValueError, match="training"):
            cr.compute([key], query, [row]*k)
    for bad in ((row[0]+1, *row[1:]), row[:3], (row[0], row[1].double(), *row[2:])):
        with pytest.raises(ValueError, match="reference"):
            cr.compute([key], query, [bad]+[row]*15)
    with pytest.raises(ValueError, match="FP32"):
        cr.prepare(Spectral(query.rgb.double()))
