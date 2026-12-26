"""FP32 signal operators for E002 PLAN §2.1–§2.5."""

from __future__ import annotations

from functools import cached_property, lru_cache
from math import pi, sqrt

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


EPS = 1e-6
BASE = tuple(f"Q{number:02d}" for number in (*range(1, 16), 24))
MECH = {
    "Q08": ["Q08_b1", "Q08_b2", "Q08_b3", "Q08_union", "Q08_low"],
    "Q09": ["Q09_high", "Q09_non_dc"],
    "Q10": ["Q10_avg_direction"],
    "Q11": ["Q11_original"],
    "Q12": ["Q12_original"],
    "Q13": ["Q13_amplitude"],
    "Q14": ["Q14_avg_direction"],
    "Q15": ["Q15_mean", "Q15_b1", "Q15_b2", "Q15_b3"],
}
GABOR_WAVELENGTHS = (4, 8, 16)
EXTENDED_WAVELENGTHS = (32, 64)
AUX = {
    "Q05": ["Q05_s1", "Q05_s3", "Q05_s8"],
    "Q10": [f"Q10_l{level}_d{direction}" for level in (1, 2) for direction in range(1, 4)],
    "Q14": [
        name
        for wavelength in GABOR_WAVELENGTHS
        for name in (f"Q14_l{wavelength}", *(f"Q14_l{wavelength}_d{d}" for d in range(1, 7)))
    ],
    "Q14_extended": [
        name
        for wavelength in EXTENDED_WAVELENGTHS
        for name in (f"Q14_l{wavelength}", *(f"Q14_l{wavelength}_d{d}" for d in range(1, 7)))
    ],
}
PARAM = {
    "Q04": [f"Q04_s{sigma}" for sigma in (1, 2, 4, 8, 16)],
    "Q09": [f"Q09_w{window}" for window in (8, 32, 64)],
    "Q14": ["Q14_extended"],
    "Q15": [name for window in (16, 64, 128) for name in (f"Q15_w{window}", f"Q15_w{window}_mean")],
}


def _reflected_indices(dim: int, before: int, after: int, device: torch.device) -> torch.Tensor:
    if dim == 1:
        return torch.zeros(1 + before + after, dtype=torch.long, device=device)
    period = 2 * (dim - 1)
    index = torch.arange(-before, dim + after, device=device).remainder_(period)
    return torch.minimum(index, period - index)


def mirror_pad(
    x: torch.Tensor, left: int, right: int, top: int, bottom: int
) -> torch.Tensor:
    """Reflect the last two dimensions without repeating endpoints."""
    if not (left or right or top or bottom):
        return x
    h, w = x.shape[-2:]
    if max(left, right) < w and max(top, bottom) < h:
        batch = x.reshape(-1, h, w)
        padded = F.pad(batch, (left, right, top, bottom), mode="reflect")
        return padded.reshape(*x.shape[:-2], h + top + bottom, w + left + right)
    if left or right:
        x = x.index_select(-1, _reflected_indices(w, left, right, x.device))
    if top or bottom:
        x = x.index_select(-2, _reflected_indices(h, top, bottom, x.device))
    return x


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _center(x: torch.Tensor) -> torch.Tensor:
    return x - x[..., :1, :1]


def _zero_mean(x: torch.Tensor) -> torch.Tensor:
    x = _center(x)
    return x - x.mean(dim=(-2, -1), keepdim=True)


@lru_cache(maxsize=64)
def _gauss_kernel(sigma: float, device: torch.device, dtype: torch.dtype, radius: int | None = None) -> torch.Tensor:
    radius = int(3 * sigma) if radius is None else radius
    coordinate = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel = torch.exp(-0.5 * (coordinate / sigma).square())
    return kernel / kernel.sum()


def gauss(x: torch.Tensor, sigma: float, radius: int | None = None) -> torch.Tensor:
    """Unit-sum separable Gaussian on HW or CHW, with reflected boundaries."""
    kernel = _gauss_kernel(sigma, x.device, x.dtype, radius)
    radius = kernel.numel() // 2
    batch = x.reshape(-1, 1, *x.shape[-2:])
    padded_x = mirror_pad(batch, radius, radius, 0, 0)
    blurred_x = F.conv2d(padded_x, kernel.view(1, 1, 1, -1))
    padded_y = mirror_pad(blurred_x, 0, 0, radius, radius)
    blurred = F.conv2d(padded_y, kernel.view(1, 1, -1, 1))
    return blurred.reshape(x.shape)


def box_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    radius = window // 2
    batch = x.reshape(-1, 1, *x.shape[-2:])
    padded = mirror_pad(batch, radius, radius, radius, radius)
    if window <= 9:
        return F.avg_pool2d(padded, window, stride=1).reshape(x.shape)
    averaged_x = F.avg_pool2d(padded, (1, window), stride=1)
    return F.avg_pool2d(averaged_x, (window, 1), stride=1).reshape(x.shape)


def sobel(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Subtract matched samples before weighting. A flat patch then produces
    # exactly zero orientation energy, including far from the image origin.
    p = mirror_pad(y, 1, 1, 1, 1)
    dx = p[:, 2:] - p[:, :-2]
    dy = p[2:, :] - p[:-2, :]
    gx = (dx[:-2] + 2*dx[1:-1] + dx[2:]) / sqrt(12.0)
    gy = (dy[:, :-2] + 2*dy[:, 1:-1] + dy[:, 2:]) / sqrt(12.0)
    return gx, gy


def _window_grid(y: torch.Tensor, window: int) -> torch.Tensor:
    step = window // 2
    h, w = y.shape
    tail_h = max(h - window, 0)
    tail_w = max(w - window, 0)
    extended_h = window + ((tail_h + step - 1) // step) * step
    extended_w = window + ((tail_w + step - 1) // step) * step
    return mirror_pad(y, 0, extended_w - w, 0, extended_h - h).unfold(
        0, window, step
    ).unfold(1, window, step)


def fill(
    vals: torch.Tensor, window: int, shape: tuple[int, int] | torch.Size | None = None
) -> torch.Tensor:
    """Overlap-average half-stride square windows and crop to the original HW."""
    # A half-window tile sees at most four adjacent window scores.
    above_left = F.pad(vals, (1, 0, 1, 0))
    above_right = F.pad(vals, (0, 1, 1, 0))
    below_left = F.pad(vals, (1, 0, 0, 1))
    below_right = F.pad(vals, (0, 1, 0, 1))
    nh, nw = vals.shape
    count_y = vals.new_ones(nh + 1)
    count_x = vals.new_ones(nw + 1)
    count_y[1:-1] = 2
    count_x[1:-1] = 2
    score = (above_left + above_right + below_left + below_right) / (
        count_y[:, None] * count_x[None, :]
    )
    step = window // 2
    filled = score.repeat_interleave(step, dim=0).repeat_interleave(step, dim=1)
    return filled if shape is None else filled[:shape[0], :shape[1]]


def _frequency(
    h: int, w: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fy = torch.fft.fftfreq(h, dtype=dtype, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, dtype=dtype, device=device)[None, :]
    return fy, fx, fy.square() + fx.square()


def _bands(radius_squared: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        (radius_squared >= (1 / 32) ** 2) & (radius_squared < (1 / 8) ** 2),
        (radius_squared >= (1 / 8) ** 2) & (radius_squared < (1 / 4) ** 2),
        radius_squared >= (1 / 4) ** 2,
    )


def _conjugate_weights(w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.full((w // 2 + 1,), 2, dtype=dtype, device=device)
    weights[0] = 1
    if w % 2 == 0:
        weights[-1] = 1
    return weights


@lru_cache(maxsize=32)
def _hann_bands(
    window: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.hann_window(window, periodic=False, dtype=dtype, device=device)
    hann = axis[:, None] * axis[None, :]
    _, _, radius_squared = _frequency(window, window, device, dtype)
    band_weights = (
        torch.stack(_bands(radius_squared))
        * _conjugate_weights(window, device, dtype)
        / hann.square().sum()
    )
    return hann, band_weights


def power(y: torch.Tensor, window: int) -> torch.Tensor:
    """Three complete-spectrum Hann-normalized powers for each half-stride window."""
    hann, band_weights = _hann_bands(window, y.device, y.dtype)
    windows = _window_grid(y, window)
    spectra = torch.fft.rfft2(_zero_mean(windows) * hann, norm="ortho")
    energy = spectra.real.square().add_(spectra.imag.square())
    return torch.einsum("hwij,bij->bhw", energy, band_weights)


@lru_cache(maxsize=32)
def _dct_matrix(window: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    samples = torch.arange(window, device=device, dtype=dtype)
    matrix = ((pi / window) * samples[:, None] * (samples[None, :] + 0.5)).cos()
    matrix *= sqrt(2.0 / window)
    matrix[0].fill_(1.0 / sqrt(window))
    return matrix


def _dct_power(y: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    windows = _zero_mean(_window_grid(y, window))
    transform = _dct_matrix(window, y.device, y.dtype)
    coefficients = transform @ windows @ transform.T
    energy = coefficients.square()
    energy[..., 0, 0] = 0
    coordinate = torch.arange(window, device=y.device)
    high = coordinate[:, None] + coordinate[None, :] >= window // 2
    return (energy * high).sum(dim=(-2, -1)), energy.sum(dim=(-2, -1))


def _haar(x: torch.Tensor, dilation: int) -> tuple[torch.Tensor, torch.Tensor]:
    top_left = x[:-dilation, :-dilation]
    top_right = x[:-dilation, dilation:]
    bottom_left = x[dilation:, :-dilation]
    bottom_right = x[dilation:, dilation:]
    top_sum, bottom_sum = top_left + top_right, bottom_left + bottom_right
    top_diff, bottom_diff = top_left - top_right, bottom_left - bottom_right
    approx = (top_sum + bottom_sum) * 0.5
    detail = torch.stack((
        (top_diff + bottom_diff) * 0.5,
        (top_sum - bottom_sum) * 0.5,
        (top_diff - bottom_diff) * 0.5,
    ))
    return approx, detail


@lru_cache(maxsize=128)
def _fft_length(n: int) -> int:
    """Smallest 2, 3, 5, 7-smooth length at least n."""
    length = n
    while True:
        remaining = length
        for factor in (2, 3, 5, 7):
            while remaining % factor == 0:
                remaining //= factor
        if remaining == 1:
            return length
        length += 1


def _kernel_fft(x: torch.Tensor, length: int, full: bool) -> torch.Tensor:
    radius = x.shape[-1] // 2
    kernel = F.pad(x[..., radius:], (0, length - x.shape[-1]))
    kernel = torch.cat((kernel, x[..., :radius]), dim=-1)
    return torch.fft.fft(kernel) if full else torch.fft.rfft(kernel)


@lru_cache(maxsize=64)
def _gabor_axes(
    wavelength: int, h: int, w: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, ...]:
    sigma = 0.56 * wavelength
    radius = int(3 * sigma)
    coordinate = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    envelope = torch.exp(-0.5 * (coordinate / sigma).square())
    angle = torch.arange(6, device=device, dtype=dtype) * (pi / 6)
    radians = 2 * pi / wavelength * coordinate[None, :]
    phase_x, phase_y = radians * angle.cos()[:, None], radians * angle.sin()[:, None]
    cos_x, cos_y = envelope * phase_x.cos(), envelope * phase_y.cos()
    sin_x, sin_y = envelope * phase_x.sin(), envelope * phase_y.sin()
    # Mean-subtract the sampled real kernel. The odd imaginary component is zero-mean.
    side = coordinate.numel()
    mean = cos_x.sum(-1) * cos_y.sum(-1) / (side * side)
    norm = (envelope.square().sum().square() - (side * mean).square()).sqrt()
    ones = torch.ones_like(coordinate)
    return (
        _kernel_fft(cos_x, w, full=False).real.contiguous(),
        _kernel_fft(cos_y, h, full=True).real.contiguous(),
        _kernel_fft(sin_x, w, full=False).imag.contiguous(),
        _kernel_fft(sin_y, h, full=True).imag.contiguous(),
        _kernel_fft(ones, w, full=False).real.contiguous(),
        _kernel_fft(ones, h, full=True).real.contiguous(),
        mean,
        norm,
    )


def _gabor(y: torch.Tensor, wavelength: int) -> torch.Tensor:
    radius = int(3 * (0.56 * wavelength))
    image_h, image_w = y.shape
    h, w = _fft_length(image_h + 2 * radius), _fft_length(image_w + 2 * radius)
    padded = mirror_pad(_center(y), radius, radius, radius, radius)
    spectrum = torch.fft.rfft2(padded, s=(h, w))
    cos_x, cos_y, sin_x, sin_y, box_x, box_y, mean, norm = _gabor_axes(
        wavelength, h, w, y.device, y.dtype
    )
    amplitudes = y.new_empty((6, image_h, image_w))
    box_response = box_y[:, None] * box_x[None, :]
    # The output crop touches neither the periodic seam nor the zero-extended region.
    # Even 1D kernels have real spectra, and odd kernels have imaginary spectra.
    for direction in range(6):
        spec_real = cos_y[direction, :, None] * cos_x[direction, None, :]
        spec_real.addcmul_(sin_y[direction, :, None], sin_x[direction, None, :], value=1.0)
        spec_real.addcmul_(box_response, mean[direction], value=-1.0)
        spec_imag = sin_y[direction, :, None] * cos_x[direction, None, :]
        spec_imag.addcmul_(cos_y[direction, :, None], sin_x[direction, None, :], value=1.0)
        real_filter = spectrum * spec_real
        imaginary_filter = (spectrum * spec_imag) * 1j
        filtered = torch.fft.irfft2(torch.stack((real_filter, imaginary_filter)), s=(h, w))
        real, imag = filtered[:, radius:radius + image_h, radius:radius + image_w]
        amplitudes[direction] = torch.hypot(real, imag) / norm[direction]
    return amplitudes


def _periodic_mean_log_amp(amplitude: torch.Tensor, w: int) -> torch.Tensor:
    log_amplitude = amplitude.clamp_min(EPS).log()
    # The missing negative-x columns appear on the opposite frequency row.
    opposite_rows = (-torch.arange(amplitude.shape[0], device=amplitude.device)).remainder_(
        amplitude.shape[0]
    )
    negative = log_amplitude.index_select(0, opposite_rows)[:, 1:(w + 1) // 2].flip(-1)
    full = torch.cat((log_amplitude, negative), dim=-1)
    horizontal = full + full.roll(1, dims=-1) + full.roll(-1, dims=-1)
    mean = (horizontal + horizontal.roll(1, dims=0) + horizontal.roll(-1, dims=0)) / 9
    return mean[:, :amplitude.shape[1]]


class Spectral:
    """Query-scoped shared intermediates for E002's spectral arms."""

    def __init__(self, rgb: torch.Tensor, pil: Image.Image | None = None):
        self.rgb = rgb
        self.pil = pil
        self.meta = {}
        self._blurs = {}
        self._powers = {}
        self._gabors = {}

    @cached_property
    def y(self) -> torch.Tensor:
        return luminance(self.rgb)

    @cached_property
    def _centered_y(self) -> torch.Tensor:
        return _center(self.y)

    @cached_property
    def _fft_shape(self) -> tuple[int, int]:
        h, w = self.y.shape
        return h + 64, w + 64

    @cached_property
    def _spectrum(self) -> torch.Tensor:
        centered = _zero_mean(self.y)
        return torch.fft.rfft2(mirror_pad(centered, 32, 32, 32, 32), norm="ortho")

    def _restore(self, spectrum: torch.Tensor) -> torch.Tensor:
        padded = torch.fft.irfft2(spectrum, s=self._fft_shape, norm="ortho")
        return padded[32:-32, 32:-32]

    def gauss(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        return gauss(x, sigma)

    def _blur(self, sigma: float) -> torch.Tensor:
        if sigma not in self._blurs:
            self._blurs[sigma] = gauss(self._centered_y, sigma)
        return self._blurs[sigma]

    @cached_property
    def _sobel(self) -> tuple[torch.Tensor, torch.Tensor]:
        return sobel(self.y)

    def sobel(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sobel

    @cached_property
    def _q04(self) -> torch.Tensor:
        return (self._centered_y - self._blur(3)).abs()

    def q04(self) -> torch.Tensor:
        return self._q04

    def gabor(self, wavelength: int) -> torch.Tensor:
        if wavelength not in GABOR_WAVELENGTHS:
            return _gabor(self.y, wavelength)
        if wavelength not in self._gabors:
            self._gabors[wavelength] = _gabor(self.y, wavelength)
        return self._gabors[wavelength]

    def power(self, window: int) -> torch.Tensor:
        if window not in self._powers:
            self._powers[window] = power(self.y, window)
        return self._powers[window]

    def fill(self, vals: torch.Tensor, window: int) -> torch.Tensor:
        return fill(vals, window, self.rgb.shape[-2:])

    def _q02(self) -> torch.Tensor:
        padded = mirror_pad(self._centered_y, 1, 1, 1, 1)
        neighbors = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        return (neighbors - 4 * self._centered_y).abs() / sqrt(20.0)

    def _q03(self) -> torch.Tensor:
        # Welford accumulation maintains true zeros in flat regions even if
        # their intensity is very different from the surrounding image.
        patches = mirror_pad(self.y, 4, 4, 4, 4).unfold(0,9,1).unfold(1,9,1)
        return torch.var(patches, dim=(-1,-2), correction=0).sqrt_()

    def _q06(self) -> torch.Tensor:
        chroma = _center(torch.stack((self.rgb[0] - self.rgb[1], self.rgb[2] - self.rgb[1])))
        residual = chroma - gauss(chroma, 16)
        return torch.hypot(*residual)

    def _q07(self) -> torch.Tensor:
        log_y = _center((self.y + 1 / 255).log())
        return (log_y - gauss(log_y, 16)).abs()

    def _q08(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        h, w = self._fft_shape
        _, _, radius_squared = _frequency(h, w, self.y.device, self.y.dtype)
        masks = dict(zip(MECH["Q08"][:3], _bands(radius_squared)))
        if "Q08_union" in want:
            masks["Q08_union"] = radius_squared >= (1 / 32) ** 2
        if "Q08_low" in want:
            masks["Q08_low"] = (radius_squared > 0) & (radius_squared < (1 / 32) ** 2)
        # Both padded dimensions are at least 65. Each band has sampled support.
        self.meta["Q08_invalid_bands"] = []
        weights = _conjugate_weights(w, self.y.device, self.y.dtype)
        primary = None
        for name, mask in masks.items():
            channel = name in MECH["Q08"][:3]
            if name in want or ("Q08" in want and channel):
                rms = ((mask * weights).sum() / (h * w)).sqrt()
                response = (self._restore(self._spectrum * mask) / rms).abs_()
                if name in want:
                    output[name] = response
                if "Q08" in want and channel:
                    primary = response if primary is None else torch.maximum(primary, response)
        if "Q08" in want:
            output["Q08"] = primary

    def _q09(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        for w in (8, 16, 32, 64):
            name = "Q09" if w == 16 else f"Q09_w{w}"
            groups = (name, *MECH["Q09"]) if w == 16 else (name,)
            if want.isdisjoint(groups):
                continue
            high, total = _dct_power(self.y, w)
            if name in want:
                output[name] = self.fill(high / (total + EPS), w)
            if w == 16:
                for mechanism, values in zip(MECH["Q09"], (high, total)):
                    if mechanism in want:
                        output[mechanism] = self.fill(values, w)

    def _q10(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        h, w = self.y.shape
        approx, detail_1 = _haar(mirror_pad(self._centered_y, 0, 3, 0, 3), 1)
        _, detail_2 = _haar(approx, 2)
        levels = (detail_1[:, :h, :w].abs(), detail_2.abs())
        if "Q10" in want:
            output["Q10"] = torch.maximum(*(x.amax(dim=0) for x in levels))
        if "Q10_avg_direction" in want:
            output["Q10_avg_direction"] = torch.maximum(*(x.mean(dim=0) for x in levels))
        for key, channel in zip(AUX["Q10"], (*levels[0], *levels[1])):
            if key in want:
                output[key] = channel

    def _q11_q12(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        if {"Q11_original", "Q12_original"} & want:
            control = gauss(self._restore(self._spectrum).square(), 2)
            for name in {"Q11_original", "Q12_original"} & want:
                output[name] = control
        if {"Q11", "Q12"} & want:
            amplitude = self._spectrum.abs()
            phase = self._spectrum / amplitude.clamp_min(EPS)
            phase = phase.masked_fill(amplitude <= EPS, 0)
            if "Q11" in want:
                output["Q11"] = gauss(self._restore(phase).square(), 2)
            if "Q12" in want:
                mean_log = _periodic_mean_log_amp(amplitude, self._fft_shape[1])
                scale = (amplitude.clamp_min(EPS).log() - mean_log).exp()
                output["Q12"] = gauss(self._restore(scale * phase).square(), 2)

    def _q13(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        h, w = self._fft_shape
        fy, fx, radius_squared = _frequency(h, w, self.y.device, self.y.dtype)
        denominator = radius_squared.sqrt().clamp_min(EPS)
        kx = fx / denominator
        ky = fy / denominator
        if w % 2 == 0:
            kx[:, -1] = 0
        if h % 2 == 0:
            ky[h // 2, :] = 0
        kx[0, 0] = ky[0, 0] = 0
        mx = torch.complex(torch.zeros_like(kx), -kx)
        my = torch.complex(torch.zeros_like(ky), -ky)
        total = None
        vector = None
        for sigma in (1, 3, 8):
            even = self._blur(sigma) - self._blur(2 * sigma)
            padded = mirror_pad(_zero_mean(even), 32, 32, 32, 32)
            spectrum = torch.fft.rfft2(padded, norm="ortho")
            rx = self._restore(spectrum * mx)
            ry = self._restore(spectrum * my)
            magnitude = (even.square() + rx.square() + ry.square()).sqrt_()
            total = magnitude if total is None else total.add_(magnitude)
            if "Q13" in want:
                if vector is None:
                    vector = [even, rx, ry]
                else:
                    for summed, component in zip(vector, (even, rx, ry)):
                        summed.add_(component)
        amplitude = total.sqrt()
        if "Q13_amplitude" in want:
            output["Q13_amplitude"] = amplitude
        if "Q13" in want:
            coherent = sum(channel.square() for channel in vector).sqrt_()
            output["Q13"] = coherent / (total + EPS) * amplitude

    def _q14(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        main = extended = averaged = None
        for wavelength in (*GABOR_WAVELENGTHS, *EXTENDED_WAVELENGTHS):
            original = wavelength in GABOR_WAVELENGTHS
            name = f"Q14_l{wavelength}"
            directions = [f"{name}_d{d}" for d in range(1, 7)]
            needs_direction = (
                name in want or not want.isdisjoint(directions)
                or "Q14_extended" in want or (original and "Q14" in want)
            )
            needs_average = original and "Q14_avg_direction" in want
            if not (needs_direction or needs_average):
                continue
            amplitude = self.gabor(wavelength)
            if needs_direction:
                deviation = (amplitude - gauss(amplitude, 16)).abs_()
                for key, response in zip(directions, deviation):
                    if key in want:
                        output[key] = response
                if name in want or {"Q14", "Q14_extended"} & want:
                    wave = deviation.amax(dim=0)
                    if name in want:
                        output[name] = wave
                    if original and "Q14" in want:
                        main = wave if main is None else torch.maximum(main, wave)
                    if "Q14_extended" in want:
                        extended = wave if extended is None else torch.maximum(extended, wave)
            if needs_average:
                ave = amplitude.mean(dim=0)
                ave = (ave - gauss(ave, 16)).abs_()
                averaged = ave if averaged is None else torch.maximum(averaged, ave)
        for key, map_ in (("Q14", main), ("Q14_extended", extended), ("Q14_avg_direction", averaged)):
            if map_ is not None:
                output[key] = map_

    def _q15(self, want: set[str], output: dict[str, torch.Tensor]) -> None:
        for w in (16, 32, 64, 128):
            name = "Q15" if w == 32 else f"Q15_w{w}"
            groups = (name, *MECH["Q15"]) if w == 32 else (name, f"{name}_mean")
            if want.isdisjoint(groups):
                continue
            powers = self.power(w)
            flat = powers.flatten(1)
            means = flat.mean(dim=1)
            strongest = means.argmax()
            dispersion = flat.square().mean(dim=1) / (means.square() + EPS)
            rarest = dispersion.argmax()
            if name in want:
                values = powers.index_select(0, rarest.reshape(1)).squeeze(0)
                output[name] = self.fill(values, w)
            if f"{name}_mean" in want:
                values = powers.index_select(0, strongest.reshape(1)).squeeze(0)
                output[f"{name}_mean"] = self.fill(values, w)
            if w == 32:
                for i in range(3):
                    if f"Q15_b{i + 1}" in want:
                        output[f"Q15_b{i + 1}"] = self.fill(powers[i], w)
            # Diagnostic convention matches the power window validity rule in SPECTRAL.md.
            window_count = powers.shape[1] * powers.shape[2]
            invalid = (powers.sum(dim=0) == 0).sum()
            by_dispersion, by_power, invalid_count = torch.stack(
                (rarest + 1, strongest + 1, invalid)
            ).tolist()
            self.meta.setdefault("Q15", {})[str(w)] = {
                "rarest_band": by_dispersion,
                "strongest_band": by_power,
                "invalid_windows": invalid_count,
                "window_count": window_count,
            }

    def _q24(self) -> torch.Tensor:
        pil = self.pil
        rgb = self.rgb
        if pil is None:
            codes = (rgb * 255).round()
            pixels = codes.permute(1, 2, 0).to(torch.uint8).cpu().numpy()
            pil = Image.fromarray(pixels, mode="RGB")
            rgb = codes / 255
        w, h = pil.size
        low = pil.resize(((w + 1) // 2, (h + 1) // 2), Image.Resampling.BICUBIC)
        reconstructed = low.resize((w, h), Image.Resampling.BICUBIC)
        values = torch.from_numpy(np.array(reconstructed, dtype=np.uint8)).permute(2, 0, 1)
        values = values.to(device=self.rgb.device, dtype=self.rgb.dtype) / 255
        return torch.linalg.vector_norm(rgb - values, dim=0)

    @torch.no_grad()
    def maps(self, want: set[str]) -> dict[str, torch.Tensor]:
        output = {}
        basic = {
            "Q01": lambda: torch.hypot(*self.sobel()),
            "Q02": self._q02,
            "Q03": self._q03,
            "Q04": self.q04,
            "Q06": self._q06,
            "Q07": self._q07,
            "Q24": self._q24,
        }
        for name in basic.keys() & want:
            output[name] = basic[name]()
        for sigma in (1, 2, 4, 8, 16):
            name = f"Q04_s{sigma}"
            if name in want:
                output[name] = (self._centered_y - self._blur(sigma)).abs_()
        if not want.isdisjoint(("Q05", *AUX["Q05"])):
            primary = None
            for sigma, name in zip((1, 3, 8), AUX["Q05"]):
                if name in want or "Q05" in want:
                    response = (self._blur(sigma) - self._blur(2 * sigma)).abs_()
                    if name in want:
                        output[name] = response
                    if "Q05" in want:
                        primary = response if primary is None else torch.maximum(primary, response)
            if "Q05" in want:
                output["Q05"] = primary
        groups = (
            ("Q08", self._q08), ("Q09", self._q09), ("Q10", self._q10),
            ("Q13", self._q13), ("Q14", self._q14), ("Q15", self._q15),
        )
        for name, operation in groups:
            group = {name, *MECH.get(name, []), *AUX.get(name, []), *PARAM.get(name, [])}
            for variant in PARAM.get(name, []):
                group.update(AUX.get(variant, []))
            if not want.isdisjoint(group):
                operation(want, output)
        if not want.isdisjoint(("Q11", "Q12", "Q11_original", "Q12_original")):
            self._q11_q12(want, output)
        return output
