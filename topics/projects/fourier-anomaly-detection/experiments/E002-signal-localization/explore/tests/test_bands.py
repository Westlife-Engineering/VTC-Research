"""CPU-only numerical and interface checks for the E002 query-only arms."""

import json

import numpy as np
import pytest
import torch

from explore import bands
from signalops.spectral import Spectral


NAMES = list(bands.SPECS)
AMP = ["FRawMasked", "FBandBalance", "FBandFlat"]
GRID = ["FPowerTotal", "FPowerBands", "FPowerTotalPhase", "FPowerBandsPhase"]


def _rgb(h, w):
    return torch.rand((3, h, w), generator=torch.Generator().manual_seed(51))


def _check(maps, diagnostics, names, shape):
    assert list(maps) == names
    for value in maps.values():
        assert value.shape == shape
        assert value.dtype == torch.float32 and value.device.type == "cpu"
        assert torch.isfinite(value).all() and (value >= 0).all()
    assert diagnostics and all(type(x) in (float, int, bool) for x in diagnostics.values())
    json.dumps(diagnostics, allow_nan=False)


def _radial_partition(h, w):
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.digitize(np.hypot(fy, fx), [1 / 32, 1 / 8, 1 / 4])


def _smooth(energy):
    axis = np.arange(-6, 7)
    kernel = np.exp(-axis**2 / 8)
    kernel /= kernel.sum()
    for dim in [1, 0]:
        pad = [(0, 0), (0, 0)]
        pad[dim] = (6, 6)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(energy, pad, mode="reflect"), len(kernel), axis=dim
        )
        energy = np.einsum("ijk,k->ij", windows, kernel)
    return energy


def _manual_power(y):
    """Direct window loops, full complex FFT and explicit overlap counts."""
    h, w = y.shape
    rows, cols = [max(1, (size + 15) // 16 - 1) for size in (h, w)]
    y = np.pad(y, ((0, (rows + 1) * 16 - h), (0, (cols + 1) * 16 - w)), mode="reflect")
    taper = np.outer(np.hanning(32), np.hanning(32))
    which = _radial_partition(32, 32)
    power = np.empty((3, rows, cols))
    for i, j in np.ndindex(rows, cols):
        tile = y[16*i:16*i+32, 16*j:16*j+32]
        coeff = np.fft.fft2((tile - tile.mean()) * taper, norm="ortho")
        for b in range(3):
            power[b, i, j] = (np.abs(coeff[which == b+1]) ** 2).sum() / (taper**2).sum()
    return power


def _manual_fill(grid, shape):
    result = np.zeros(shape)
    count = np.zeros(shape)
    for i, j in np.ndindex(grid.shape):
        tile = np.s_[16*i:16*i+32, 16*j:16*j+32]
        result[tile] += grid[i, j]
        count[tile] += 1
    return result / count


def test_registry_and_invalid_requests():
    assert set(NAMES) == {*AMP, *GRID, "FKurtosis"}
    json.dumps(bands.SPECS, allow_nan=False)
    for name, spec in bands.SPECS.items():
        assert spec["k"] == 0 and spec["setup"] and spec["controls"]
        assert name not in spec["controls"]
    for names in ([], ["Q11"], ["FKurtosis", "FKurtosis"]):
        with pytest.raises(ValueError):
            bands.compute(names, Spectral(_rgb(1, 1)))


@pytest.mark.parametrize("shape", [(1, 1), (1, 64), (63, 1), (13, 8), (32, 33), (67, 96), (102, 83)])
def test_shapes_exact_group_independence_and_diagnostics(shape):
    rgb = _rgb(*shape)
    query = Spectral(rgb)
    full, diagnostics = bands.compute(NAMES, query)
    _check(full, diagnostics, NAMES, shape)
    for names in [[name] for name in NAMES] + [NAMES[::-2], NAMES[2:7], NAMES[::-1]]:
        maps, diag = bands.compute(names, Spectral(rgb))
        _check(maps, diag, names, shape)
        assert all(torch.equal(maps[name], full[name]) for name in names)
        assert diag.items() <= diagnostics.items()
    assert all(torch.equal(bands.compute([name], query)[0][name], full[name]) for name in NAMES)
    assert query.meta == {}
    q15 = query.maps({"Q15", "Q15_b1", "Q15_b2", "Q15_b3"})
    original = query.meta["Q15"]["32"]
    assert diagnostics["f_kurt_q15_band"] == original["rarest_band"]
    assert diagnostics["f_kurt_mean_band"] == original["strongest_band"]
    assert diagnostics["f_power_empty_windows"] == original["invalid_windows"]
    assert diagnostics["f_power_windows"] == original["window_count"]
    winner = diagnostics["f_kurt_new_band"]
    if winner:
        assert torch.equal(full["FKurtosis"], q15[f"Q15_b{winner}"])
    else:
        assert not full["FKurtosis"].any()


def test_lazy_family_dependencies():
    first = Spectral(_rgb(47, 83))
    _, d1 = bands.compute(["FBandFlat"], first)
    assert not first._powers and all(k.startswith("f_amp_") for k in d1)
    second = Spectral(_rgb(47, 83))
    _, d2 = bands.compute(["FPowerTotal"], second)
    assert "_spectrum" not in vars(second) and list(second._powers) == [32]
    assert all(k.startswith("f_power_") and "bands_" not in k for k in d2)


@pytest.mark.parametrize("shape", [(43, 82), (54, 67)])
def test_amplitude_full_two_sided_reference(shape):
    query = Spectral(_rgb(*shape))
    maps, diag = bands.compute(AMP, query)
    y = query.y.numpy().astype(np.float64)
    spectrum = np.fft.fft2(np.pad(y - y.mean(), 32, mode="reflect"), norm="ortho")
    amplitude = np.abs(spectrum)
    valid = amplitude > 1e-6
    which = _radial_partition(*spectrum.shape)
    scale = np.ones_like(amplitude)
    assert diag["f_amp_active_bins"] == valid.sum()
    for b in range(4):
        keep = (which == b) & valid
        rms = np.sqrt((amplitude[keep]**2).mean())
        assert diag[f"f_amp_b{b}_bins"] == keep.sum()
        assert diag[f"f_amp_b{b}_rms"] == pytest.approx(rms, rel=1e-5)
        scale[keep] = rms
    for name, magnitude in zip(AMP, (amplitude, amplitude / scale, scale)):
        coeff = np.where(valid, magnitude * np.exp(1j * np.angle(spectrum)), 0)
        raw = np.fft.ifft2(coeff, norm="ortho").real[32:-32, 32:-32]
        np.testing.assert_allclose(maps[name].numpy(), _smooth(raw**2), atol=3e-6, rtol=1e-5)


def test_amplitude_active_support_boundary_and_constant_empty():
    query = Spectral(_rgb(12, 21))
    h, w = query._fft_shape
    query._spectrum = torch.zeros((h, w // 2 + 1), dtype=torch.complex64)
    query._spectrum[0, 1] = 1e-6
    query._spectrum[0, 2] = 5e-7
    maps, diag = bands.compute(AMP, query)
    assert diag["f_amp_active_bins"] == 0
    assert all(not value.any() for value in maps.values())
    assert query.maps({"Q11_original"})["Q11_original"].max() > 0
    constant = torch.tensor([0.1, 0.8, 0.45])[:, None, None].expand(3, 48, 96)
    maps, diag = bands.compute(NAMES, Spectral(constant))
    _check(maps, diag, NAMES, (48, 96))
    assert all(not value.any() for value in maps.values())
    assert diag["f_kurt_new_band"] == 0 and diag["f_kurt_q15_band"] == 1
    assert diag["f_power_empty_windows"] == diag["f_power_windows"] == 10
    assert diag["f_kurt_half_same"] and diag["f_kurt_double_same"]
    assert not diag["f_kurt_changed"]


@pytest.mark.parametrize("shape", [(89, 121), (79, 102)])
def test_power_full_two_sided_reference(shape):
    query = Spectral(_rgb(*shape))
    maps, diag = bands.compute(["FKurtosis", *GRID], query)
    power = _manual_power(query.y.numpy().astype(np.float64))
    np.testing.assert_allclose(query.power(32).numpy(), power, atol=1e-8, rtol=1e-5)
    mean = power.mean(axis=(1, 2))
    k = (power**2).mean(axis=(1, 2)) / mean**2
    for b in range(3):
        assert diag[f"f_kurt_b{b+1}_new"] == pytest.approx(k[b], rel=1e-5)
        retained = mean[b]**2 / (mean[b]**2 + 1e-6)
        assert diag[f"f_kurt_b{b+1}_eps_retained"] == pytest.approx(retained, rel=1e-5)
        assert diag[f"f_kurt_b{b+1}_q15"] == pytest.approx(retained*k[b], rel=1e-5)
    np.testing.assert_allclose(maps["FKurtosis"].numpy(), _manual_fill(power[k.argmax()], shape),
                               atol=1e-8, rtol=1e-5)
    for name in GRID:
        inputs = power if "Bands" in name else [power.sum(axis=0)]
        energy = []
        for p in inputs:
            envelope = np.log1p(p / p.mean())
            centered = envelope - envelope.mean()
            spectrum = np.fft.fft2(np.pad(centered, 4, mode="reflect"), norm="ortho")
            magnitude = np.abs(spectrum)
            if name.endswith("Phase"):
                spectrum = np.exp(1j * np.angle(spectrum))
            coeff = np.where(magnitude > 1e-6, spectrum, 0)
            grid = np.fft.ifft2(coeff, norm="ortho").real[4:-4, 4:-4]
            energy.append(grid**2)
        expected = _manual_fill(np.mean(energy, axis=0), shape)
        np.testing.assert_allclose(maps[name].numpy(), expected, atol=8e-5, rtol=3e-5)


def test_kurtosis_dynamic_range_scaling_ties_and_shared_zero_windows():
    query = Spectral(_rgb(48, 48))
    power = torch.tensor([[[0.01, 0.01], [0.01, 0.01]],
                          [[0.002, 0.0], [0.0, 0.0]],
                          [[0.0, 0.0], [0.0, 0.0]]])
    query._powers[32] = power
    maps, diag = bands.compute(["FKurtosis"], query)
    assert diag["f_kurt_q15_band"] == 1 and diag["f_kurt_double_q15_band"] == 2
    assert diag["f_kurt_changed"] and diag["f_kurt_new_band"] == 2
    assert diag["f_kurt_half_same"] and diag["f_kurt_double_same"]
    assert diag["f_kurt_b2_new"] == 4 and diag["f_kurt_b3_new"] == 0
    assert torch.equal(maps["FKurtosis"], query.fill(power[1], 32))
    # Scale only the intermittent band into a regime where squaring P underflows.
    power[1] *= 1e-22
    power[2] = power[1]
    _, diag = bands.compute(["FKurtosis"], query)
    assert diag["f_kurt_b2_new"] == diag["f_kurt_b3_new"] == 4
    assert diag["f_kurt_new_band"] == 2
    flat = power.flatten(1)
    _, k = bands._dispersion(flat)
    _, extended = bands._dispersion(torch.cat((flat, torch.zeros_like(flat)), dim=1))
    torch.testing.assert_close(extended, 2 * k, rtol=0, atol=0)


def test_native_long_frame_without_reduction():
    shape = (1056, 4224)
    query = Spectral(_rgb(*shape))
    maps, diag = bands.compute(NAMES, query)
    _check(maps, diag, NAMES, shape)
    assert diag["f_amp_total_bins"] == (1056 + 64) * (4224 + 64)
    assert diag["f_power_windows"] == 65 * 263
    assert diag["f_kurt_half_same"] and diag["f_kurt_double_same"]
