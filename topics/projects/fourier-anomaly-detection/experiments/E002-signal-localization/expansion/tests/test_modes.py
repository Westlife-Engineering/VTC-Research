"""Independent spectral, interpolation and interface checks for §2.6 S1/S2."""

import json
import math
import re

import pytest
import torch
import torch.nn.functional as F

from expansion import modes as m
from signalops.spectral import Spectral, mirror_pad


def gray(y):
    return Spectral(y.expand(3, -1, -1))


def noise(shape):
    return torch.rand(shape, generator=torch.Generator().manual_seed(42))


def checked(name, query):
    out, diag = m.compute(name, query)
    assert list(out) == m.SPECS[name]["outputs"]
    json.dumps(diag, allow_nan=False)
    assert diag["reconstruction_max_abs"] < 3e-6
    assert diag["residual_energy_fraction"] >= 0
    for z in out.values():
        assert z.shape == query.y.shape and z.device == query.rgb.device
        assert z.dtype == torch.float32 and z.is_contiguous()
        assert torch.isfinite(z).all() and z.min() >= 0
    return out, diag


def test_contract_and_query_only_access():
    json.dumps(m.SPECS, allow_nan=False)
    assert set(m.SPECS) == {"LogGabor", "VMD", "BEMD"}
    ids = set()
    for name, spec in m.SPECS.items():
        assert spec["controls"] == ["Q13", "Q14", "Q15"]
        assert spec["outputs"][0] == name
        for key in spec["outputs"]:
            assert re.fullmatch(r"[A-Za-z0-9_]+", key) and key not in ids
            ids.add(key)
        q = gray(noise((7, 9)))
        with pytest.raises(ValueError, match="query only"):
            m.compute(name, q, q)
        with pytest.raises(ValueError, match="FP32"):
            m.compute(name, gray(q.y.double()))
        with pytest.raises(ValueError, match="non-finite"):
            m.compute(name, gray(torch.full((5, 6), float("nan"))))
    assert len(ids) == 20


@pytest.mark.parametrize("shape", [(1, 1), (43, 1), (8, 18), (39, 52)])
def test_constant_zero_maps(shape):
    query = gray(torch.full(shape, 0.73))
    for name in m.SPECS:
        maps, d = checked(name, query)
        assert d["degenerate"] and d["stop"] == "constant" and d["iterations"] == 0
        assert all(v.count_nonzero() == 0 for v in maps.values())


@pytest.mark.parametrize("shape", [(1, 7), (8, 1), (39, 56), (38, 57), (17, 29), (24, 48)])
def test_signed_splits_fixed_fusion_and_repeatability(shape):
    rgb = noise((3, *shape))
    q = Spectral(rgb)
    baseline = q.maps({"Q13"})["Q13"].clone()
    original_spectrum = q._spectrum.clone()
    for name in m.SPECS:
        out, diag = checked(name, q)
        repeated, other = checked(name, Spectral(rgb))
        assert diag == other
        for key in out:
            torch.testing.assert_close(out[key], repeated[key], atol=0, rtol=0)
        if name == "LogGabor":
            assert out[name].max() <= 1
            expected = torch.stack([out[f"LogGabor_d{i}"] for i in range(1, 7)]).amax(0)
        else:
            n = 4 if name == "VMD" else 3
            expected = sum(out[f"{name}_m{i}"].square() for i in range(1, n + 1)).sqrt()
        torch.testing.assert_close(out[name], expected)
    torch.testing.assert_close(q._spectrum, original_spectrum, atol=0, rtol=0)
    torch.testing.assert_close(q.maps({"Q13"})["Q13"], baseline, atol=0, rtol=0)


@pytest.mark.parametrize("location", [(0, -1), (35, 42)])
def test_impulse_and_sparse_extrema(location):
    image = torch.zeros(71, 85)
    image[location] = 1
    q = gray(image)
    for name in ("LogGabor", "VMD"):
        out, _ = checked(name, q)
        assert out[name][location] > 0
    out, d = checked("BEMD", q)
    assert d["degenerate"] and d["extracted"] == 0 and d["stop"] == "insufficient_extrema"
    assert not out["BEMD"].any()
    torch.testing.assert_close(out["BEMD_residual"], (image - image.mean()).abs())


@pytest.mark.parametrize("axis,channel", [(1, 1), (0, 4)])
def test_log_gabor_orientation_of_step_edge(axis, channel):
    y, x = torch.meshgrid(torch.arange(96), torch.arange(128), indexing="ij")
    z = (x >= 64).float() if axis else (y >= 48).float()
    out, d = checked("LogGabor", gray(z))
    assert len(d["noise_thresholds"]) == 6
    peaks = torch.stack([out[f"LogGabor_d{i}"].max() for i in range(1, 7)])
    assert 1 + peaks.argmax().item() == channel
    assert peaks[channel - 1] > 0.1
    assert peaks[(channel + 2) % 6] < 0.01 * peaks[channel - 1]


def test_log_gabor_explicit_even_odd_filters_and_phase_energy():
    """FP64 reference forms the two real quadratures and uses phase differences."""
    q = gray(noise((55, 81)))
    out, diag = checked("LogGabor", q)
    values = q.y.double()
    f = torch.fft.fft2(mirror_pad(values - values.mean(), 32, 32, 32, 32), norm="ortho")
    h, w = f.shape
    fy = torch.fft.fftfreq(h, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(w, dtype=torch.float64)[None, :]
    r = torch.hypot(fx, fy)
    gate = torch.ones_like(r)
    lo = (r < 1 / 32)
    gate[lo] = (1 - ((64 * r[lo] - 1).clamp_min(0) * math.pi).cos()) / 2
    hi = r > 0.4
    gate[hi] = (1 + ((r[hi] - 0.4).clamp_max(0.1) * 10 * math.pi).cos()) / 2
    rem = torch.fft.ifft2(f * (1 - gate), norm="ortho").real[32:-32, 32:-32]
    torch.testing.assert_close(out["LogGabor_residual"], rem.abs().float(), atol=1e-6, rtol=1e-5)
    totals, numerators = [], []
    for i in range(6):
        theta = i * math.pi / 6
        dot = fx * (0 if i == 3 else math.cos(theta)) + fy * math.sin(theta)
        angle = (dot.abs() / r.clamp_min(1e-6)).clamp_max(1).acos()
        angular = torch.exp(-0.5 * (angle / math.radians(20)).square())
        pairs, filters = [], []
        for wave in (4, 8, 16):
            radial = torch.exp(-0.5 * ((r.clamp_min(1e-6) * wave).log() / math.log(0.55)).square())
            even = angular * radial * gate
            odd = -1j * torch.sign(dot) * even
            norm = (even.square() + odd.abs().square()).mean().sqrt()
            filters.append((even + 1j * odd) / norm)
            a, b = [torch.fft.ifft2(f * gain / norm, norm="ortho").real for gain in (even, odd)]
            pairs.append(torch.complex(a, b)[32:-32, 32:-32])
        modes = torch.stack(pairs)
        amp = modes.abs()
        tau = amp[0].median() / math.sqrt(2 * math.log(2))
        threshold = tau * sum(filters).abs().square().mean().sqrt() * (
            math.sqrt(math.pi / 2) + 2 * math.sqrt((4 - math.pi) / 2)
        )
        assert diag["noise_thresholds"][i] == pytest.approx(threshold.item(), abs=2e-6)
        delta = modes.angle() - modes.sum(0).angle()
        energy = (amp * (delta.cos() - delta.sin().abs())).sum(0)
        totals.append(amp.sum(0))
        width = (amp.sum(0) / amp.amax(0) - 1) / 2
        numerators.append((energy - threshold).clamp_min(0) / (1 + (10 * (0.5 - width)).exp()))
    norm = torch.stack(totals).amax(0) + 1e-6
    for i, expected in enumerate(numerators, 1):
        torch.testing.assert_close(out[f"LogGabor_d{i}"], (expected / norm).float(),
                                   atol=4e-6, rtol=2e-5)


@pytest.mark.parametrize("shape", [(31, 32), (32, 31)])
def test_vmd_two_sweeps_against_dense_complex_analytic_projection(monkeypatch, shape):
    """Reference updates full complex spectra then projects inverse modes to real."""
    monkeypatch.setattr(m, "_VMD", {**m._VMD, "max_sweeps": 2})
    q = gray(noise(shape))
    gains, error, d = m._vmd_fit(q)
    assert not d["converged"] and d["stop"] == "sweep_limit" and d["iterations"] == 2
    y = q.y.double()
    source = torch.fft.fft2(mirror_pad(y - y.mean(), 32, 32, 32, 32), norm="ortho")
    h, w = source.shape
    fy = torch.fft.fftfreq(h, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(w, dtype=torch.float64)[None, :]
    r2 = fy.square() + fx.square()
    fx[fx == -0.5] = 0
    fy[fy == -0.5] = 0
    a = 1 / (8 * math.sqrt(2))
    centers = [(0, 0), (1 / 8, 0), (a, a), (0, 1 / 8), (-a, a)]
    parts = [torch.zeros_like(source) for _ in centers]
    dual = torch.zeros_like(source)
    for _ in range(2):
        for i, (cx, cy) in enumerate(centers):
            target = source - sum(other for k, other in enumerate(parts) if k != i) + dual
            dot = cx * fx + cy * fy
            cost = r2 + cx**2 + cy**2 - 2 * dot
            analytic = target * (1 + dot.sign()) / (1 + 64 * cost)
            if i:
                p = analytic.abs().square()
                centers[i] = ((p * fx).sum() / p.sum(), (p * fy).sum() / p.sum())
            spatial = torch.fft.ifft2(analytic, norm="ortho").real
            parts[i] = torch.fft.fft2(spatial, norm="ortho")
        residual = source - sum(parts)
        dual = dual + residual
    for gain, ref in zip([*gains, error], [*parts, residual]):
        expected = torch.fft.ifft2(ref, norm="ortho").real[32:-32, 32:-32]
        torch.testing.assert_close(q._restore(gain * q._spectrum), expected.float(),
                                   atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(torch.tensor(d["centers_xy"]), torch.tensor(centers[1:]).float(),
                               atol=2e-6, rtol=1e-5)


def test_vmd_four_carriers_and_nyquist_degeneracy():
    # Both the reflect seam and the DFT seam preserve these period-ten cosines.
    x = torch.arange(126, dtype=torch.float32)
    y = torch.arange(116, dtype=torch.float32)[:, None]
    a, b = [torch.cos(2 * torch.pi * ((v + 5) % 10 - 5) / 10) for v in (x, y)]
    q = gray(0.5 + 0.125 * (a + b + 2 * a * b))
    _, d = checked("VMD", q)
    assert d["converged"] and not d["degenerate"]
    assert d["iterations"] < 64 and d["residual_energy_fraction"] < 1e-6
    found = torch.tensor(d["centers_xy"])
    target = torch.tensor([[0.1, 0], [0, 0.1], [0.1, 0.1], [-0.1, 0.1]])
    err = torch.minimum(torch.cdist(found, target), torch.cdist(-found, target))
    assert err.min(dim=0).values.max() < 1e-4
    checker = gray((x % 2).expand(116, -1))
    _, d = checked("VMD", checker)
    assert d["degenerate"] and d["inactive_modes"] == [1, 2, 3, 4]
    assert d["held_sweeps"] == [d["iterations"]] * 4
    out, _ = checked("LogGabor", checker)
    torch.testing.assert_close(out["LogGabor_residual"], torch.full_like(checker.y, 0.5))


def test_dilated_tent_matches_explicit_dense_reflected_filter():
    signal = noise((4, 5, 17))
    cascade = signal
    for step in (1, 2, 4, 8, 16, 32):
        cascade = m._tent_step(cascade, step)
        radius = 2 * step
        k = 1 - torch.arange(1 - radius, radius, dtype=torch.float64).abs() / radius
        full = mirror_pad(signal.double(), *([radius - 1] * 4))
        expected = F.conv2d(full[:, None], (k[:, None] * k[None, :])[None, None])
        torch.testing.assert_close(cascade, expected[:, 0].float(), atol=1e-5, rtol=2e-6)


def test_sparse_interpolant_extrema_clamping_and_sift_reconstruction():
    x = torch.zeros(19, 139)
    x[0, 0], x[2, 2], x[1, 4], x[6, 5] = 1, -1, 0.7, -0.8
    extrema, _ = m._extrema(x)
    # A flat zero next to a peak qualifies as a tied minimum. A wholly flat
    # 3x3 neighborhood does not. Isolate four prescribed knots for this test.
    assert extrema[1, 0, 1] and not extrema[:, :, -1].any()
    mask = torch.stack((x > 0, x < 0))
    assert extrema[mask].all()
    top, bot, largest = m._envelopes(x, mask, [2, 2])
    assert largest >= x.shape[-1]
    assert (top >= x).all() and (bot <= x).all()
    assert torch.equal(top[mask[0]], x[mask[0]]) and torch.equal(bot[mask[1]], x[mask[1]])
    assert top[:, -1].min() > 0.69 and bot[:, -1].max() < -0.79
    original = noise((57, 81)) - 0.5
    imfs, residual, history = m._bemd_fit(original)
    assert len(imfs) == len(history) == 3
    torch.testing.assert_close(sum(imfs) + residual, original, atol=1e-6, rtol=0)
    for rec in history:
        assert 2 <= rec["sifts"] <= 8
        if rec["stop"] == "tolerance":
            assert rec["update_energy_ratio"] <= 0.01
        else:
            assert rec["stop"] == "sift_limit" and rec["sifts"] == 8


def test_single_scale_checkerboard_does_not_invent_extra_imfs():
    x = (torch.arange(38)[:, None] + torch.arange(64)[None, :]).float() % 2
    out, d = checked("BEMD", gray(x))
    assert d["extracted"] == 1 and d["stop"] == "insufficient_extrema"
    assert d["stages"][0]["sifts"] == 2 and d["stages"][0]["stop"] == "tolerance"
    torch.testing.assert_close(out["BEMD_m1"], torch.full_like(x, 0.5))
    for suffix in ("m2", "m3", "residual"):
        assert torch.count_nonzero(out[f"BEMD_{suffix}"]) == 0
