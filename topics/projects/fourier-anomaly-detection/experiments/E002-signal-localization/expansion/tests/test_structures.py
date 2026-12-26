"""Synthetic CPU checks for the E002 structural expansions, no dataset dependencies."""

import json
import math
import re

import pytest
import torch

from expansion import structures as s
from signalops.relational import Relational, block_descriptors
from signalops.spectral import Spectral


def _rng(seed=19):
    return torch.Generator().manual_seed(seed)


def _gray(y):
    return Spectral(y.expand(3, -1, -1).contiguous())


def _check(name, q, ref=None):
    maps, diag = s.compute(name, q, ref)
    assert list(maps) == s.SPECS[name]["outputs"]
    for value in maps.values():
        assert value.shape == q.y.shape and value.is_contiguous()
        assert value.device == q.rgb.device and value.dtype == torch.float32
        assert torch.isfinite(value).all() and value.min() >= 0
    json.dumps(diag, allow_nan=False)
    return maps, diag


def test_registry_and_observation_boundary():
    expected = dict(Notch="Q20", Lattice="Q20", BlockPC="R02",
                    Graph="Q19", LineNFA="Q23", RegionNFA="Q23")
    assert set(s.SPECS) == set(expected)
    outputs = []
    json.dumps(s.SPECS, allow_nan=False)
    for name, spec in s.SPECS.items():
        assert spec["controls"] == [expected[name]]
        assert spec["outputs"][0] == name
        assert {"version", "solver", "init", "stop"} <= spec["setup"].keys()
        outputs.extend(spec["outputs"])
    assert len(set(outputs)) == len(outputs)
    assert all(re.fullmatch("[A-Za-z0-9_]+", key) for key in outputs)
    q = Spectral(torch.zeros(3, 45, 69))
    with pytest.raises(ValueError):
        s.compute("Graph", q, q)
    with pytest.raises(ValueError):
        s.compute("BlockPC", q)
    with pytest.raises(ValueError):
        s.compute("BlockPC", q, Spectral(torch.zeros(3, 69, 45)))
    with pytest.raises(ValueError):
        s.compute("LineNFA", Spectral(q.rgb.double()))
    with pytest.raises(KeyError):
        s.compute("missing", q)


@pytest.mark.parametrize("hw", [(1, 1), (48, 63), (129, 102)])
def test_flat_image(hw):
    q = _gray(torch.full(hw, 0.37))
    for name in s.SPECS:
        maps, diag = _check(name, q, q if name == "BlockPC" else None)
        assert all(not value.any() for value in maps.values())
        if name in {"Notch", "Lattice", "BlockPC"}:
            assert diag["failed"]


@pytest.mark.parametrize("hw", [(63, 118), (110, 79)])
def test_odd_rectangular_impulse_repeats(hw):
    y = torch.zeros(hw)
    y[0, -1] = 1
    q = _gray(y)
    original = q.rgb.clone()
    for name in s.SPECS:
        ref = q if name == "BlockPC" else None
        maps, diag = _check(name, q, ref)
        again, second = _check(name, q, ref)
        assert diag == second
        assert all(torch.equal(a, again[k]) for k, a in maps.items())
    assert torch.equal(q.rgb, original)


def test_notch_suppresses_the_known_frequency():
    y = torch.cos(torch.arange(160) * (math.pi/4))[None, :].repeat(128, 1)
    maps, diag = _check("Notch", _gray(0.4*y + 0.5))
    assert diag["peaks_yx"][0] == [0, 28]
    assert diag["removed_band_fraction"] > 0.8
    assert maps["Notch"].norm() < 0.2 * maps["Notch_base"].norm()


@pytest.mark.parametrize("hw", [(81, 87), (82, 88), (83, 90)])
def test_notch_wrapped_distance_and_hermitian_axes(hw):
    h, w = hw
    centers = [[h-1, 3], [1, 1], [h//2, w//2]]
    result = s._notch_gain(h, w, centers, torch.ones(h, w//2+1, dtype=torch.bool))
    iy, ix = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    expected = torch.ones(h, w)
    for y, x in centers:
        for sign in (-1, 1):
            dy = (iy - sign*y + h//2) % h - h//2
            dx = (ix - sign*x + w//2) % w - w//2
            d2 = dx.square() + dy.square()
            candidate = torch.where(d2 <= 16, 1 - torch.exp(-d2/(2*1.25**2)), 1.0)
            expected = torch.minimum(expected, candidate)
    torch.testing.assert_close(result, expected[:, :w//2+1], atol=0, rtol=0)


@pytest.mark.parametrize("shear", [0, 3])
def test_lattice_recovers_xy_periods_and_signed_defects(shear):
    tile = 0.1 + torch.rand((7, 11), generator=_rng()) * 0.8
    y, x = torch.meshgrid(torch.arange(111), torch.arange(133), indexing="ij")
    signal = tile[y % 7, (x - shear*(y//7)) % 11]
    signal[62, 50] += 0.1
    signal[25, 83] -= 0.1
    maps, diag = _check("Lattice", _gray(signal))
    assert diag["stable"] and diag["no_support"] == 0
    (ax, ay), (bx, by) = diag["basis_xy"]
    assert abs(ax*by - ay*bx) == 77
    for dx, dy in diag["basis_xy"]:
        assert dy % 7 == 0 and (dx - shear*(dy//7)) % 11 == 0
    assert torch.count_nonzero(maps["Lattice"] > 1e-5) == 2
    assert float(maps["Lattice_bright"][62, 50]) == pytest.approx(0.1, abs=1e-6)
    assert float(maps["Lattice_dark"][25, 83]) == pytest.approx(0.1, abs=1e-6)
    assert torch.equal(maps["Lattice"], maps["Lattice_bright"] + maps["Lattice_dark"])


def test_lattice_no_2d_support_falls_back_to_q20():
    y = torch.rand(1, 127, generator=_rng()).repeat(96, 1)
    q = _gray(y)
    maps, diag = _check("Lattice", q)
    assert diag["failed"] and diag["fallback"] == "Q20"
    expected = Relational(q).maps({"Q20"})["Q20"]
    torch.testing.assert_close(maps["Lattice"], expected, atol=0, rtol=0)


def test_lattice_rejects_locally_unstable_peaks():
    signal = torch.rand((7, 11), generator=_rng()).repeat(16, 12)
    signal[:56] = torch.rand(signal[:56].shape, generator=_rng(101))
    q = _gray(signal)
    maps, diag = _check("Lattice", q)
    assert diag["failed"] and diag["reason"] == "unstable_quadrants"
    assert len(diag["quadrant_cosines"]) == 2
    assert torch.equal(maps["Lattice"], Relational(q).maps({"Q20"})["Q20"])


@pytest.mark.parametrize("displacement", [(5, -3), (-4, 6), (7, 0)])
def test_block_phase_integer_shift_and_exposed_edges(displacement):
    dx, dy = displacement
    ref = Spectral(torch.rand((3, 192, 256), generator=_rng()))
    q = Spectral(ref.rgb.roll((dy, dx), (-2, -1)))
    maps, diag = _check("BlockPC", q, ref)
    assert diag["tests"] == 6
    if dx == 7:
        assert diag["rejected"]["shift_limit"] == 6 and diag["failed"]
        expected = (q.rgb - ref.rgb).norm(dim=0)
    else:
        assert diag["accepted"] == diag["modal_count"] == 6
        assert diag["modal_xy"] == [dx, dy]
        assert diag["adjacent_valid"] == diag["adjacent_equal"] == 7
        assert diag["exposed_block_pixels"] > 0
        expected = Relational(q, ref).maps({"R02"})["R02"]
    torch.testing.assert_close(maps["BlockPC"], expected, atol=2e-7, rtol=2e-6)


def test_block_phase_tracks_piecewise_translation():
    ref = Spectral(torch.rand((3, 192, 384), generator=_rng()))
    q = ref.rgb.roll((3, 4), (-2, -1))
    q[:, :, 192:] = ref.rgb.roll((-5, -4), (-2, -1))[:, :, 192:]
    q = Spectral(q)
    maps, diag = _check("BlockPC", q, ref)
    assert diag["accepted"] >= 8
    assert diag["modal_count"] < diag["accepted"]
    actual = maps["BlockPC"][8:-8]
    assert not actual[:, 8:128].any() and not actual[:, 256:-8].any()
    assert actual.mean() < Relational(q, ref).maps({"R02"})["R02"].mean()


def test_block_phase_nonuniform_overlap_explicit_oracle():
    g = _rng()
    q, ref = torch.rand((2, 3, 143, 207), generator=g)
    dx = torch.tensor([[3, -5, 0], [4, 0, -3]])
    dy = torch.tensor([[1, 0, 5], [-1, -4, 2]])
    actual, exposed = s._block_difference(q, ref, dx, dy)
    total = torch.zeros(143, 207)
    count = torch.zeros_like(total)
    invalid = 0
    exposed_pixels = torch.zeros_like(total, dtype=torch.bool)
    for i in range(2):
        for j in range(3):
            y, x = torch.meshgrid(torch.arange(64*i, min(143, 64*i+128)),
                                  torch.arange(64*j, min(207, 64*j+128)), indexing="ij")
            v, u = y-dy[i, j], x-dx[i, j]
            bad = (v < 0) | (u < 0) | (v >= 143) | (u >= 207)
            invalid += int(bad.sum())
            exposed_pixels[y[bad], x[bad]] = True
            u[bad], v[bad] = x[bad], y[bad]
            total[y, x] += (q[:, y, x] - ref[:, v, u]).norm(dim=0)
            count[y, x] += 1
    assert exposed == invalid
    painted = torch.zeros_like(exposed_pixels)
    for x0, y0, x1, y1 in s._exposed_rects(143, 207, dx, dy):
        painted[y0:y1, x0:x1] = True
    assert torch.equal(painted, exposed_pixels)
    torch.testing.assert_close(actual, total/count, atol=2e-7, rtol=2e-6)


def test_graph_dense_directed_weights_and_changed_order():
    q = Spectral(torch.rand((3, 93, 111), generator=_rng()))
    maps, diag = _check("Graph", q)
    base = Relational(q).maps({"Q19"})["Q19"][::16, ::16].flatten()
    features = block_descriptors(q)
    h, w, _ = features.shape
    rows = features.reshape(-1, 10)
    results, tests = [], 0
    for i, feature in enumerate(rows):
        keep = [j for j in range(h*w)
                if max(abs(i//w - j//w), abs(i%w - j%w)) > 1]
        tests += len(keep)
        differences = feature - rows[keep]
        d2 = differences.square().sum(1)
        order = d2.argsort(stable=True)[:5]
        weights = torch.softmax(-d2[order] / 0.02, dim=0)
        results.append((weights[:, None] * differences[order]).sum(0).norm())
    assert diag["tests"] == tests and diag["isolated"] == 0
    assert 1 <= diag["mean_effective_degree"] <= 5
    actual = maps["Graph"][::16, ::16].flatten()
    torch.testing.assert_close(actual, torch.stack(results))
    assert not torch.equal(base.argsort(), actual.argsort())


def test_segment_null_search_and_binomial_counts():
    h, w = 131, 137
    y = torch.zeros(h, w)
    y[65:] = 1
    maps, diag = _check("LineNFA", _gray(y))
    m = 0
    for length in (17, 33):
        for d in range(8):
            my = 1 + round((length//2)*abs(math.sin(math.pi*d/8)))
            mx = 1 + round((length//2)*abs(math.cos(math.pi*d/8)))
            m += (h-2*my) * (w-2*mx)
    assert diag["tests"] == m == sum(diag["tests_by_length"].values())
    assert diag["significant_segments"] > 0
    assert maps["LineNFA"].max().item() == pytest.approx(-math.log10(m * 0.125**33))
    assert not maps["LineNFA"][:64].any() and not maps["LineNFA"][66:].any()
    assert len(s._segments(h, w)[4][2]) < 17  # 45 degrees at length 17 has repeat samples.
    for n in (13, 17, 23, 33):
        for k, score in enumerate(s._line_lookup(n, m)):
            p = sum(math.comb(n, j) * .125**j * .875**(n-j) for j in range(k, n+1))
            assert score == pytest.approx(max(0, -math.log10(m*p)))


def test_region_null_geometry_search_penalty_and_ties():
    # Hold the residual histogram fixed. Only the four-connectivity changes.
    q = _gray(torch.zeros(100, 100))
    q.q04()[10:15, 10:20] = 1
    clustered, diag = _check("RegionNFA", q)
    expected = -math.log10(3 * 10000 * 16**49 * 50*51 * .005**50)
    assert diag["tests"] == 3 and diag["root_threshold_trials"] == 30000
    assert all(level["active"] == level["largest"] == 50 for level in diag["levels"])
    assert clustered["RegionNFA"].max().item() == pytest.approx(expected, abs=1e-5)
    assert clustered["RegionNFA"].count_nonzero() == 50
    q.q04().zero_().diagonal()[:50] = 1
    isolated, other = _check("RegionNFA", q)
    assert other["tests"] == 3*50 and not isolated["RegionNFA"].any()
    q.q04().fill_(0.5)
    tied, d = _check("RegionNFA", q)
    assert d["tests"] == 0 and not tied["RegionNFA"].any()


def test_full_sheet_geometry_synthetic():
    ref = Spectral(torch.rand((3, 1056, 4224), generator=_rng(1011)))
    for name in s.SPECS:
        q = Spectral(ref.rgb.roll((2, -5), (-2, -1)))
        _, diag = _check(name, q, ref if name == "BlockPC" else None)
        if name == "BlockPC":
            assert diag["modal_xy"] == [-5, 2]
            assert diag["modal_count"] == diag["tests"] == 1040
        if name == "Graph":
            assert diag["anchors"] == 512


def test_rejected_low_dynamic_range_preserves_all_rgb_ties():
    r = (127+torch.randint(0,4,(3,224,896),generator=_rng(2))).float()/255
    q = r.roll(7,-1)
    maps,info = s.compute('BlockPC',Spectral(q),Spectral(r))
    assert info['accepted']==0
    assert torch.equal(maps['BlockPC'],s.rel._rgb_distance(q,r))
