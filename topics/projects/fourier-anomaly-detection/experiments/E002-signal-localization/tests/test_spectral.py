from math import pi

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from signalops.spectral import (
    AUX,
    BASE,
    MECH,
    PARAM,
    Spectral,
    _dct_power,
    _haar,
    _window_grid,
    fill,
    gauss,
    mirror_pad,
    power,
)


IDS = set(BASE)
for catalog in (AUX, MECH, PARAM):
    IDS.update(name for names in catalog.values() for name in names)


def grayscale(y):
    return y[None].repeat(3, 1, 1)


def noise(shape, seed=42):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (6, 1), (21, 17)])
def test_all_requests_constant_and_finite(shape):
    engine = Spectral(grayscale(torch.full(shape, 0.5)))
    outputs = engine.maps(IDS | {"R01", "unknown"})
    assert outputs.keys() == IDS
    for name, result in outputs.items():
        assert result.dtype == torch.float32, name
        assert result.shape == shape, name
        assert torch.isfinite(result).all(), name
        assert torch.count_nonzero(result) == 0, name
    for diagnostic in engine.meta["Q15"].values():
        assert diagnostic["rarest_band"] == diagnostic["strongest_band"] == 1
        assert diagnostic["invalid_windows"] == diagnostic["window_count"]


@pytest.mark.parametrize("shape", [(5, 7), (8, 6), (135, 143)])
def test_non_square_maps_repeat_and_agree_with_full_request(shape):
    image = noise((3, *shape))
    engine = Spectral(image)
    full = engine.maps(IDS)
    assert full.keys() == IDS
    for key, expected in full.items():
        assert expected.shape == shape and (expected >= 0).all()
        assert torch.isfinite(expected).all(), key
        got = Spectral(image).maps({key})
        assert got.keys() == {key}
        torch.testing.assert_close(got[key], expected, atol=0, rtol=0, msg=key)
    for key, expected in engine.maps(IDS).items():
        torch.testing.assert_close(full[key], expected, atol=0, rtol=0, msg=key)


def test_reflection_and_stride_coverage():
    x = torch.tensor([[0.0, 1.0, 2.0]])
    padded = mirror_pad(x, 4, 3, 2, 4)
    row = torch.tensor([0, 1, 2, 1, 0, 1, 2, 1, 0, 1], dtype=x.dtype)
    torch.testing.assert_close(padded, row.expand(7, -1))
    vals = torch.tensor([[1.0, 2.0, 6.0], [4.0, 8.0, 3.0]])
    actual = fill(vals, 8, (10, 13))
    expected = torch.zeros((12, 16))
    counts = torch.zeros_like(expected)
    for i in range(2):
        for j in range(3):
            patch = (slice(4 * i, 4 * i + 8), slice(4 * j, 4 * j + 8))
            expected[patch] += vals[i, j]
            counts[patch] += 1
    torch.testing.assert_close(actual, (expected / counts)[:10, :13], atol=0, rtol=0)


@pytest.mark.parametrize("size", [(16, 17), (17, 16), (17, 19)])
def test_q08_and_q11_fft_roundtrip_and_even_odd_weights(size):
    engine = Spectral(noise((3, *size)))
    y = engine.y - engine.y.mean()
    padded = mirror_pad(y, 32, 32, 32, 32)
    spectrum = torch.fft.fft2(padded, norm="ortho")
    h, w = padded.shape
    r2 = torch.fft.fftfreq(h)[:, None].square() + torch.fft.fftfreq(w)[None, :].square()
    masks = {
        "Q08_b1": (r2 >= (1 / 32) ** 2) & (r2 < (1 / 8) ** 2),
        "Q08_b2": (r2 >= (1 / 8) ** 2) & (r2 < (1 / 4) ** 2),
        "Q08_b3": r2 >= (1 / 4) ** 2,
        "Q08_union": r2 >= (1 / 32) ** 2,
        "Q08_low": (r2 > 0) & (r2 < (1 / 32) ** 2),
    }
    outputs = engine.maps({"Q08", *masks, "Q11_original", "Q12_original", "Q12", "Q11"})
    torch.testing.assert_close(torch.fft.ifft2(spectrum, norm="ortho").real, padded)
    for key, mask in masks.items():
        filtered = torch.fft.ifft2(spectrum * mask, norm="ortho").real[32:-32, 32:-32]
        expected = filtered.abs() / mask.float().mean().sqrt()
        torch.testing.assert_close(outputs[key], expected, atol=2e-6, rtol=1e-5, msg=key)
    torch.testing.assert_close(outputs["Q08"], torch.stack([
        outputs[f"Q08_b{i}"] for i in (1, 2, 3)
    ]).amax(dim=0))
    torch.testing.assert_close(outputs["Q11_original"], gauss(y.square(), 2), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(outputs["Q12_original"], outputs["Q11_original"], atol=0, rtol=0)

    amplitude = spectrum.abs()
    log_amp = amplitude.clamp_min(1e-6).log()
    mean_log = sum(log_amp.roll((dy, dx), (0, 1))
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)) / 9
    phase = (spectrum / amplitude.clamp_min(1e-6)).masked_fill(amplitude <= 1e-6, 0)
    for name, modified in (("Q11", phase), ("Q12", phase * (log_amp - mean_log).exp())):
        expected = torch.fft.ifft2(modified, norm="ortho").real[32:-32, 32:-32]
        torch.testing.assert_close(outputs[name], gauss(expected.square(), 2), atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("cycles,band", [(2, "low"), (8, "b1"), (24, "b2"), (48, "b3")])
def test_known_sinusoid_dominates_its_fourier_band(cycles, band):
    axis = torch.arange(129, dtype=torch.float32) / 128
    x = (0.5 + 0.25 * (2 * pi * cycles * axis).cos()).expand(75, -1)
    engine = Spectral(grayscale(x))
    channels = engine.maps({"Q08_low", "Q08_b1", "Q08_b2", "Q08_b3"})
    best = max(channels, key=lambda name: channels[name].square().mean().item())
    assert best == f"Q08_{band}"


def test_local_dct_parseval_and_haar_detail_energy():
    y = noise((23, 41))
    engine = Spectral(grayscale(y))
    for window in (8, 16, 32, 64):
        patches = _window_grid(engine.y, window)
        variance_sum = (patches - patches.mean(dim=(-1, -2), keepdim=True)).square().sum(dim=(-1, -2))
        high, total = _dct_power(engine.y, window)
        assert (high <= total).all()
        torch.testing.assert_close(total, variance_sum, atol=1e-5, rtol=3e-6)
    patch = torch.tensor([[1.0, 2.0], [8.0, 4.0]])
    _, details = _haar(patch, 1)
    torch.testing.assert_close(details.square().sum(), (patch - patch.mean()).square().sum())
    maps = engine.maps({"Q10", *AUX["Q10"], "Q10_avg_direction"})
    levels = [torch.stack([maps[f"Q10_l{level}_d{d}"] for d in range(1, 4)]) for level in (1, 2)]
    torch.testing.assert_close(maps["Q10"], torch.stack(levels).amax(dim=(0, 1)))
    torch.testing.assert_close(maps["Q10_avg_direction"], torch.stack(levels).mean(dim=1).amax(dim=0))


@pytest.mark.parametrize("window", [16, 32, 64, 128])
def test_hann_power_full_spectrum_and_band_selection(window):
    y = noise((37, 53))
    windows = _window_grid(y, window)
    hann = torch.hann_window(window, periodic=False)
    hann_2d = hann[:, None] * hann[None, :]
    data = (windows - windows.mean(dim=(-1, -2), keepdim=True)) * hann_2d
    f = torch.fft.fft2(data, norm="ortho").abs().square()
    frequencies = torch.fft.fftfreq(window).square()
    r2 = frequencies[:, None] + frequencies[None, :]
    bands = [
        (r2 >= (1 / 32) ** 2) & (r2 < (1 / 8) ** 2),
        (r2 >= (1 / 8) ** 2) & (r2 < (1 / 4) ** 2),
        r2 >= (1 / 4) ** 2,
    ]
    expected = torch.stack([(f * mask).sum(dim=(-1, -2)) for mask in bands]) / hann_2d.square().sum()
    torch.testing.assert_close(power(y, window), expected, atol=1e-7, rtol=1e-5)
    engine = Spectral(grayscale(y))
    base = "Q15" if window == 32 else f"Q15_w{window}"
    outputs = engine.maps({base, f"{base}_mean"})
    means = expected.mean(dim=(1, 2))
    rare = (expected.square().mean(dim=(1, 2)) / (means.square() + 1e-6)).argmax()
    strong = means.argmax()
    torch.testing.assert_close(outputs[base], fill(expected[rare], window, y.shape))
    torch.testing.assert_close(outputs[f"{base}_mean"], fill(expected[strong], window, y.shape))
    assert engine.meta["Q15"][str(window)]["rarest_band"] == rare.item() + 1


@pytest.mark.parametrize("wavelength", [4, 8, 16, 32, 64])
def test_gabor_fft_equals_direct_spatial_kernels(wavelength):
    engine = Spectral(noise((3, 13, 17)))
    sigma = 0.56 * wavelength
    radius = int(3 * sigma)
    lattice = torch.arange(-radius, radius + 1, dtype=torch.float64)
    yy, xx = torch.meshgrid(lattice, lattice, indexing="ij")
    envelope = (-0.5 * (xx.square() + yy.square()) / sigma**2).exp()
    kernels = []
    for angle in torch.arange(6, dtype=torch.float64) * (pi / 6):
        wave = ((xx * angle.cos() + yy * angle.sin()) * (2 * pi / wavelength))
        real = envelope * wave.cos()
        imag = envelope * wave.sin()
        real -= real.mean()
        imag -= imag.mean()
        norm = (real.square().sum() + imag.square().sum()).sqrt()
        kernels.extend((real / norm, imag / norm))
    padded = mirror_pad(engine.y.double(), radius, radius, radius, radius)
    responses = F.conv2d(padded[None, None], torch.stack(kernels)[:, None])[0]
    torch.testing.assert_close(
        engine.gabor(wavelength), torch.hypot(responses[::2], responses[1::2]).float(), atol=5e-6, rtol=1e-4
    )


def test_gabor_direction_and_ablation_order():
    x = torch.arange(85, dtype=torch.float32)
    y = (0.5 + 0.25 * (2 * pi * x / 8).cos()).expand(69, -1)
    engine = Spectral(grayscale(y))
    magnitude = engine.gabor(8)[:, 24:-24, 24:-24].mean(dim=(1, 2))
    assert torch.argmax(magnitude).item() == 0
    params = {"Q14", "Q14_avg_direction", "Q14_extended", *AUX["Q14"], *AUX["Q14_extended"]}
    maps = engine.maps(params)
    simple = []
    for wavelength in (4, 8, 16):
        mean_direction = engine.gabor(wavelength).mean(dim=0)
        simple.append((mean_direction - gauss(mean_direction, 16)).abs())
    torch.testing.assert_close(maps["Q14_avg_direction"], torch.stack(simple).amax(dim=0))
    for name, wavelengths in (("Q14", (4, 8, 16)), ("Q14_extended", (4, 8, 16, 32, 64))):
        torch.testing.assert_close(maps[name], torch.stack([maps[f"Q14_l{l}"] for l in wavelengths]).amax(dim=0))


def test_phase_amplitude_bound_for_border_impulse():
    y = torch.zeros((39, 37))
    y[0, -1] = 1
    response = Spectral(grayscale(y)).maps({"Q13", "Q13_amplitude", "Q04", "Q01"})
    assert response["Q13"].max() > 0
    assert (response["Q13"] <= response["Q13_amplitude"] + 1e-6).all()
    assert response["Q04"].argmax().item() == y.shape[1] - 1
    mirrored = Spectral(grayscale(y.flip(1))).maps({"Q01", "Q04"})
    for name in mirrored:
        torch.testing.assert_close(mirrored[name].flip(1), response[name])


def test_pil_roundtrip_half_up_and_m_scale_nondegenerate():
    h, w = 672, 673
    data = torch.randint(0, 256, (h, w, 3), generator=torch.Generator().manual_seed(42), dtype=torch.uint8)
    pil = Image.fromarray(data.numpy(), mode="RGB")
    rgb = data.permute(2, 0, 1).contiguous().float() / 255
    actual = Spectral(rgb, pil).maps({"Q24"})["Q24"]
    smaller = pil.resize((337, 336), Image.Resampling.BICUBIC)
    restored = smaller.resize(pil.size, Image.Resampling.BICUBIC)
    recovered = torch.from_numpy(np.array(restored)).permute(2, 0, 1).float() / 255
    expected = torch.linalg.vector_norm(rgb - recovered, dim=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.count_nonzero(actual) > 0


@pytest.mark.parametrize("shape", [(17, 16), (16, 17)])
def test_riesz_coherence_matches_bilateral_complex_fft(shape):
    engine = Spectral(noise((3, *shape)))
    response = engine.maps({"Q13", "Q13_amplitude"})
    h, w = (dim + 64 for dim in shape)
    fy = torch.fft.fftfreq(h, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(w, dtype=torch.float64)[None, :]
    radius = torch.hypot(fx, fy).clamp_min(1e-6)
    axis_x = fx / radius
    axis_y = fy / radius
    if w % 2 == 0:
        axis_x[:, w // 2] = 0
    if h % 2 == 0:
        axis_y[h // 2, :] = 0
    vectors = []
    for sigma in (1, 3, 8):
        y = engine.y.double()
        band = gauss(y, sigma) - gauss(y, 2 * sigma)
        spectrum = torch.fft.fft2(mirror_pad(band - band.mean(), 32, 32, 32, 32), norm="ortho")
        rx = torch.fft.ifft2(spectrum * (-1j * axis_x), norm="ortho")
        ry = torch.fft.ifft2(spectrum * (-1j * axis_y), norm="ortho")
        assert rx.imag.abs().max() < 1e-6 and ry.imag.abs().max() < 1e-6
        vectors.append(torch.stack((band, rx.real[32:-32, 32:-32], ry.real[32:-32, 32:-32])))
    vectors = torch.stack(vectors)
    total = torch.linalg.vector_norm(vectors, dim=1).sum(dim=0)
    coherent = torch.linalg.vector_norm(vectors.sum(dim=0), dim=0)
    torch.testing.assert_close(response["Q13_amplitude"], total.sqrt().float(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(response["Q13"], (total.sqrt() * coherent / (total + 1e-6)).float(), atol=2e-6, rtol=1e-5)
