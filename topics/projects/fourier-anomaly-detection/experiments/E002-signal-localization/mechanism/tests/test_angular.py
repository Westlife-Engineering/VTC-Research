"""CPU-only synthetic checks. The reference uses a full, double-precision DFT."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mechanism import angular as a
from signalops.spectral import Spectral, _zero_mean


NAMES = ["APlus", "AMinus", "ATaperPlus", "ATaperMinus"]


def _texture(h, w, line=None):
    x = torch.arange(w, dtype=torch.float32)
    image = .32 + .10 * torch.rand(h, w, generator=torch.Generator().manual_seed(34))
    image += .16 * torch.sin(x * (torch.pi / 4))
    if line is not None:
        image[:, line] += .3
    return image.expand(3, h, w).contiguous()


def _audit(diag):
    json.dumps(diag, allow_nan=False)
    assert all(type(v) in (float, int) for v in diag.values())
    counts = [diag[f"a_r{j:02d}_bins"] for j in range(1, 16)]
    assert sum(counts) == diag["a_active_bins"]
    assert counts.count(0) == diag["a_empty_rings"]
    assert sum(0 < n < 8 for n in counts) == diag["a_sparse_rings"]
    assert -1.00001 <= diag["a_axis_cos2"] <= 1.00001
    for estimator in ("plain", "taper"):
        assert 0 <= diag[f"a_{estimator}_h_rms"] <= 1.00001
        assert 0 <= diag[f"a_{estimator}_max_center_error"] <= 1e-5
    for name in NAMES:
        errors = [diag[f"a_{name}_r{j:02d}_power_rel"] for j in range(1, 16)]
        assert min(errors) >= 0 and max(errors) == diag[f"a_{name}_max_power_rel"] <= 1e-5
        assert all(n or error == 0 for n, error in zip(counts, errors))


def test_specs():
    assert list(a.SPECS) == NAMES
    assert all(s["k"] == 0 for s in a.SPECS.values())
    assert a.SPECS["APlus"]["controls"] == ["Q11", "AMinus"]
    assert a.SPECS["ATaperPlus"]["controls"] == ["Q11", "ATaperMinus", "APlus"]
    json.dumps(a.SPECS, allow_nan=False)
    for invalid in ([], ["Q11"], ["APlus", "APlus"]):
        with pytest.raises(ValueError):
            a.compute(invalid, Spectral(_texture(73, 88)))


@pytest.mark.parametrize("shape", [(1, 1), (1, 91), (76, 1), (43, 87), (81, 64), (128, 128)])
def test_q11_identity_and_exact_group_independence(shape):
    image = _texture(*shape)
    query = Spectral(image)
    original = query.maps({"Q11"})["Q11"]
    phase, layout, amp, weights, _, center = a._base(query)
    profile = a._profile(layout, weights, center, amp)[0]
    unchanged = a._steer(phase, layout, profile, 0)
    assert torch.equal(unchanged, phase)
    assert torch.equal(original, query.gauss(query._restore(unchanged).square(), 2))
    maps, diag = a.compute(NAMES, query)
    _audit(diag)
    assert list(maps) == NAMES
    for name, v in maps.items():
        assert v.shape == shape and v.dtype == torch.float32
        assert torch.isfinite(v).all() and (v >= 0).all()
        isolated, empty = a.compute([name], Spectral(image.clone()), diagnostics=False)
        assert not empty and torch.equal(v, isolated[name])
    reordered, other = a.compute(NAMES[::-1], query)
    assert list(reordered) == NAMES[::-1] and other == diag
    assert all(torch.equal(maps[m], reordered[m]) for m in NAMES)
    assert torch.equal(original, query.maps({"Q11"})["Q11"])


def _smooth(x):
    gaussian = np.exp(-np.arange(-6, 7)**2 / 8)
    gaussian /= gaussian.sum()
    for dim in [1, 0]:
        bounds = [(0, 0), (0, 0)]
        bounds[dim] = (6, 6)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, bounds, mode="reflect"), 13, axis=dim
        )
        x = np.einsum("hwk,k->hw", windows, gaussian)
    return x


def _reference(y, taper):
    padded = np.pad(y-y.mean(), 32, mode="reflect")
    h, w = padded.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    theta = np.arctan2(fy, fx)
    u = np.stack((np.cos(2*theta), np.sin(2*theta)), axis=-1)
    radius = np.hypot(fy, fx)
    f = np.fft.fft2(padded, norm="ortho")
    active = np.abs(f) > 1e-6
    phase = np.where(active, np.exp(1j*np.angle(f)), 0)
    if taper:
        def envelope(n):
            edge = (1-np.cos(np.pi*np.arange(32)/32)) / 2
            return np.r_[edge, np.ones(n-64), edge[::-1]]

        padded *= np.outer(envelope(h), envelope(w))
    energy = np.abs(np.fft.fft2(padded, norm="ortho"))**2
    profile = np.zeros((h, w))
    moment = np.zeros((15, 2))
    counts = []
    for j in range(1, 16):
        keep = active & (radius >= j/32) & (radius < (j+1)/32)
        counts.append(keep.sum())
        if not energy[keep].sum():
            continue
        unit = u[keep]
        mean = unit.mean(0)
        m = np.average(unit, axis=0, weights=energy[keep]) - mean
        moment[j-1] = m
        c = (unit - mean) @ m
        profile[keep] = c / max(1, abs(c).max())
    result = []
    for sign in (1, -1):
        output = np.fft.ifft2(phase * np.sqrt(1 + .5*sign*profile), norm="ortho")
        result.append(_smooth(output.real[32:-32, 32:-32]**2))
    return padded, moment, counts, result


@pytest.mark.parametrize("shape", [(67, 94), (72, 79), (64, 64)])
def test_independent_full_spectrum_on_edge_line(shape):
    query = Spectral(_texture(*shape, line=0))
    maps, diag = a.compute(NAMES, query)
    _audit(diag)
    tapered = a._tapered_input(query)
    assert torch.equal(tapered[32:-32, 32:-32], _zero_mean(query.y))
    assert not tapered[[0, -1]].any() and not tapered[:, [0, -1]].any()
    assert diag["a_delta_m_rms"] > 0 and diag["a_delta_h_rms"] > 0
    for taper, label, names in ((False, "plain", NAMES[:2]), (True, "taper", NAMES[2:])):
        padded, moment, counts, result = _reference(query.y.numpy().astype(np.float64), taper)
        if taper:
            np.testing.assert_allclose(tapered, padded, atol=1e-7)
        assert counts == [diag[f"a_r{j:02d}_bins"] for j in range(1, 16)]
        np.testing.assert_allclose(
            [diag[f"a_{label}_mx"], diag[f"a_{label}_my"]], moment.mean(0), atol=2e-6
        )
        for name, response in zip(names, result):
            np.testing.assert_allclose(maps[name], response, rtol=2e-5, atol=8e-6)


@pytest.mark.parametrize("line", [0, 1, 48, -1])
def test_horizontal_vertical_rotation(line):
    rgb = _texture(80, 97, line=line)
    maps, d = a.compute(NAMES, Spectral(rgb))
    rotated, r = a.compute(NAMES, Spectral(rgb.rot90(1, (1, 2)).contiguous()))
    for label in ("plain", "taper"):
        assert d[f"a_{label}_mx"] > .1 and r[f"a_{label}_mx"] < -.1
        for axis in "xy":
            key = f"a_{label}_m{axis}"
            assert d[key] == pytest.approx(-r[key], abs=1e-6)
    for name in NAMES:
        torch.testing.assert_close(rotated[name], maps[name].rot90(1), rtol=2e-5, atol=1e-5)


def test_sparse_diagonal_orientation_support_and_exact_cutoffs():
    query = Spectral(torch.zeros(3, 64, 64))
    # Known conjugate pairs in an artificial 128x128 DFT. Positive y points down.
    spectrum = torch.zeros((128, 65), dtype=torch.complex64)
    spectrum[8, 8], spectrum[-8, 8] = 4., 1.
    spectrum[0, 3], spectrum[0, 4] = 3., 2e-6
    spectrum[0, 12], spectrum[0, 64] = 1e-6, 2.
    query._spectrum = spectrum
    _, diag = a.compute(NAMES, query)
    _audit(diag)
    assert (diag["a_active_bins"], diag["a_empty_rings"], diag["a_sparse_rings"]) == (6, 13, 2)
    assert diag["a_plain_weak_rings"] == 1 and diag["a_plain_fragile_rings"] == 2
    assert diag["a_taper_zero_power_rings"] == 2
    assert diag["a_plain_mx"] == 0 and diag["a_plain_my"] == pytest.approx((15/17)/15)
    phase, layout, amp, weights, _, center = a._base(query)
    profile, _, _ = a._profile(layout, weights, center, amp)
    plus = a._steer(phase, layout, profile, 1)
    minus = a._steer(phase, layout, profile, -1)
    assert plus[8, 8].abs() > 1 > plus[-8, 8].abs()
    assert minus[8, 8].abs() < 1 < minus[-8, 8].abs()
    assert torch.equal(plus[0], phase[0]) and not plus[0, 12]
    torch.testing.assert_close(plus.abs().square() + minus.abs().square(), 2*phase.abs().square())


def test_constant_and_uniform_amplitude():
    q = Spectral(torch.tensor([.2, .7, .4])[:, None, None].expand(3, 77, 128))
    maps, d = a.compute(NAMES, q)
    _audit(d)
    assert d["a_empty_rings"] == 15 and not d["a_axis_weight"]
    assert all(not v.any() for v in maps.values())
    h, w = q._fft_shape
    q._spectrum = torch.ones(h, w//2 + 1, dtype=torch.complex64)
    maps, d = a.compute(NAMES, q)
    assert d["a_plain_h_rms"] == d["a_taper_h_rms"] == 0
    assert all(torch.equal(v, q.maps({"Q11"})["Q11"]) for v in maps.values())


@pytest.mark.parametrize("shape", [(1056, 4224), (2048, 2448)])
def test_native_rasters(shape):
    maps, d = a.compute(NAMES, Spectral(_texture(*shape, line=1)))
    _audit(d)
    assert all(v.shape == shape and torch.isfinite(v).all() for v in maps.values())
