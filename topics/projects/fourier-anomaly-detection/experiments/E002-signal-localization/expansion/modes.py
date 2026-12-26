"""E002 §2.6, S1/S2. Single-image, full-resolution FP32 operators."""

from __future__ import annotations

from math import cos, hypot, isfinite, log, pi, sin, sqrt

import torch
import torch.nn.functional as F

from signalops.spectral import (
    EPS, Spectral, _conjugate_weights, _frequency, _reflected_indices, _zero_mean, mirror_pad,
)


_WAVES = (4, 8, 16)
_ANGLES = (0, 30, 60, 90, 120, 150)
_TAPER = (1 / 64, 1 / 32, 0.4, 0.5)
_VMD_ANGLES = (0, 45, 90, 135)
_IMFS = 3
_COMMON = {
    "version": 1, "torch": str(torch.__version__), "dtype": "float32",
    "input": "Y - mean(Y)", "boundary": "reflect", "eps": EPS,
}
_FFT = {"pad": 32, "norm": "ortho", "frequency": "cycles/pixel"}
_CONTROLS = ["Q13", "Q14", "Q15"]
_LG = {
    **_COMMON, **_FFT, "solver": "oriented analytic log-Gabor phase congruency",
    "wavelengths": list(_WAVES), "angles_deg": list(_ANGLES),
    "sigma_on_f": 0.55, "sigma_theta_deg": 20, "cosine_taper": list(_TAPER),
    "kernel_norm": "complex L2", "noise_sd": 2, "spread_cutoff": 0.5,
    "spread_gain": 10, "pc_denominator": "max direction sum amplitude + eps",
    "primary": "max of 6 direction PC scores",
    "residual": "abs of inverse transform using 1 - cosine taper",
}
_VMD = {
    **_COMMON, **_FFT, "solver": "2D-VMD Gauss-Seidel scaled dual ascent",
    "fixed_dc": True, "initial_angles_deg": list(_VMD_ANGLES), "initial_radius": 0.125,
    "init_modes_and_dual": 0, "bandwidth_penalty": 64, "dual_step": 1.0,
    "max_sweeps": 64, "max_update_energy_ratio": 1e-5,
    "max_primal_energy_ratio": 1e-4, "max_center_shift": 5e-4, "nearby_centers": 1e-3,
    "primary": "L2 of four free modes", "residual": "abs of inverse spectral misfit",
}
_BEMD = {
    **_COMMON, "solver": "BEMD with interpolating reflected tensor tent envelopes",
    "max_imfs": _IMFS, "initial_sift": "remaining signal", "extrema_window": 3,
    "min_extrema_each": 2, "min_tent_radius": 4, "spacing_multiplier": 2,
    "min_tent_weight": 0.25, "min_sifts": 2, "max_sifts": 8,
    "max_update_energy_ratio": 0.01, "primary": "L2 of extracted IMFs",
    "residual": "abs of final spatial remainder",
}
SPECS = {
    "LogGabor": {
        "controls": _CONTROLS.copy(), "setup": _LG,
        "outputs": ["LogGabor", *(f"LogGabor_d{i}" for i in range(1, 7)), "LogGabor_residual"],
    },
    "VMD": {
        "controls": _CONTROLS.copy(), "setup": _VMD,
        "outputs": ["VMD", "VMD_dc", *(f"VMD_m{i}" for i in range(1, 5)), "VMD_residual"],
    },
    "BEMD": {
        "controls": _CONTROLS.copy(), "setup": _BEMD,
        "outputs": ["BEMD", *(f"BEMD_m{i}" for i in range(1, _IMFS + 1)), "BEMD_residual"],
    },
}


def _ramp(x, low, high):
    return (1 - ((x - low) / (high - low)).clamp_(0, 1).mul_(pi).cos_()) * 0.5


def _log_bank(h, w, y):
    """Full DFT lattice. The taper zeros DC and both possible Nyquist lines."""
    fy = torch.fft.fftfreq(h, device=y.device, dtype=y.dtype)[:, None]
    fx = torch.fft.fftfreq(w, device=y.device, dtype=y.dtype)[None, :]
    radius = torch.hypot(fx, fy)
    a, b, c, d = _TAPER
    taper = _ramp(radius, a, b) * (1 - _ramp(radius, c, d))
    rho = radius.clamp_min_(EPS).log_()
    coeff = -0.5 / log(_LG["sigma_on_f"]) ** 2
    radial = [(rho + log(wave)).square_().mul_(coeff).exp_().mul_(taper) for wave in _WAVES]
    return fx, fy, taper, radial


def _oriented_pc(spectrum, fx, fy, radial, angle):
    # One-sided real Fourier gain yields a spatial complex quadrature pair.
    # The opposite direction is implicitly its complex conjugate.
    c, s = _axis(angle)
    dot = c * fx + s * fy
    delta = torch.atan2((c * fy - s * fx).abs_(), dot.abs())
    sigma = _LG["sigma_theta_deg"] * pi / 180
    angular = delta.square_().mul_(-0.5 / sigma**2).exp_().mul_(dot.sign_().add_(1))
    responses = []
    sum_filter = torch.zeros_like(angular)
    for band in radial:
        gain = angular * band
        gain.div_(gain.square().mean().sqrt().clamp_min(EPS))
        sum_filter.add_(gain)
        z = torch.fft.ifft2(spectrum * gain, norm="ortho")
        responses.append(z[32:-32, 32:-32].contiguous())
    # The summed filter norm accounts for correlated scales under white noise.
    tau = responses[0].abs().median() / sqrt(2 * log(2))
    threshold = tau * sum_filter.square().mean().sqrt() * (
        sqrt(pi / 2) + _LG["noise_sd"] * sqrt((4 - pi) / 2)
    )
    coherent = sum(responses)
    direction = coherent / coherent.abs().clamp_min(EPS)
    energy = torch.zeros_like(coherent.real, memory_format=torch.contiguous_format)
    total = torch.zeros_like(energy)
    strongest = torch.zeros_like(energy)
    for z in responses:
        amp = z.abs()
        total.add_(amp)
        strongest = torch.maximum(strongest, amp)
        aligned = z * direction.conj()
        energy.add_(aligned.real).sub_(aligned.imag.abs())
    width = ((total / strongest.clamp_min(EPS) - 1) / (len(radial) - 1)).clamp_(0, 1)
    spread = ((width - _LG["spread_cutoff"]) * _LG["spread_gain"]).sigmoid_()
    return (energy - threshold).clamp_min_(0).mul_(spread), total, threshold


def _axis(angle):
    # Exact zeros avoid a preferred sign at bins orthogonal to an axis.
    t = angle * pi / 180
    return (0.0 if angle == 90 else cos(t)), (0.0 if angle == 0 else sin(t))


def _log_gabor(query, y):
    spectrum = torch.fft.fft2(mirror_pad(y, 32, 32, 32, 32), norm="ortho")
    fx, fy, taper, radial = _log_bank(*spectrum.shape, y)
    main = torch.zeros_like(y)
    maps = {"LogGabor": main}
    thresholds = []
    largest = torch.zeros_like(y)
    for i, angle in enumerate(_ANGLES, 1):
        numerator, total, t = _oriented_pc(spectrum, fx, fy, radial, angle)
        maps[f"LogGabor_d{i}"] = numerator
        torch.maximum(largest, total, out=largest)
        thresholds.append(t)
    # Normalizing each direction by its own amplitude would give almost
    # orthogonal leakage at a straight edge the same vote as a strong response.
    largest.add_(EPS)
    peaks = []
    for i in range(1, len(_ANGLES) + 1):
        pc = maps[f"LogGabor_d{i}"].div_(largest).clamp_max_(1)
        torch.maximum(main, pc, out=main)
        peaks.append(pc.amax())
    # This is a linear support split before phase scoring. PC has no inverse.
    band = torch.fft.ifft2(spectrum * taper, norm="ortho").real[32:-32, 32:-32]
    remainder = torch.fft.ifft2(spectrum * (1 - taper), norm="ortho").real[32:-32, 32:-32]
    maps["LogGabor_residual"] = remainder.abs()
    diag = _split_diagnostics(y, band, remainder)
    levels, maxima = torch.stack((torch.stack(thresholds), torch.stack(peaks))).tolist()
    zeros = [i for i, peak in enumerate(maxima, 1) if peak == 0]
    diag.update(iterations=0, converged=None, stop="direct", degenerate=len(zeros) == len(_ANGLES),
                zero_directions=zeros, noise_thresholds=levels)
    return maps, diag


def _split_diagnostics(y, part, remainder):
    error = (part + remainder - y).abs().amax()
    energy = remainder.square().sum() / y.square().sum().clamp_min(EPS)
    err, fraction = torch.stack((error, energy)).tolist()
    return {"reconstruction_max_abs": err, "residual_energy_fraction": fraction}


def _vmd_fit(query):
    """Real spectral gains represent signed modes exactly up to FP32 rounding.

    For an even conjugate pair, the positive half-plane selects the closer of
    +center and -center. The real part of the analytic inverse therefore uses
    the same scalar gain at both bins. No full complex field per sweep is needed.
    """
    h, w = query._fft_shape
    y, spectrum = query.y, query._spectrum
    fy, fx, radius2 = _frequency(h, w, y.device, y.dtype)
    # Average the ambiguous coordinate at an even-axis Nyquist alias only
    # for signed projections. The radial bandwidth still uses its true square.
    if w % 2 == 0:
        fx[0, -1] = 0
    if h % 2 == 0:
        fy[h // 2, 0] = 0
    power = spectrum.real.square().add_(spectrum.imag.square())
    power.mul_(_conjugate_weights(w, y.device, y.dtype))
    power.div_(power.sum().clamp_min(EPS))
    centers = [y.new_tensor(_axis(a)) * _VMD["initial_radius"] for a in _VMD_ANGLES]
    gains = [torch.zeros_like(power) for _ in range(1 + len(centers))]
    residual = torch.ones_like(power)
    dual = torch.zeros_like(power)
    penalty = _VMD["bandwidth_penalty"]
    dc_denominator = 1 + penalty * radius2
    held = torch.zeros(len(centers), dtype=torch.int64, device=y.device)
    for it in range(1, _VMD["max_sweeps"] + 1):
        update = y.new_zeros(())
        shifts, inactive = [], []
        for k, old in enumerate(gains):
            if k == 0:
                denominator = dc_denominator
            else:
                center = centers[k - 1]
                dot = fx * center[0] + fy * center[1]
                dist2 = (radius2 + center.square().sum() - 2 * dot.abs()).clamp_min_(0)
                denominator = dist2.mul_(penalty).add_(1)
            new = (residual + old + dual).div_(denominator)
            change = new - old
            residual.sub_(change)
            update.add_((power * change.square_()).sum())
            gains[k] = new
            if k == 0:
                continue
            weighted = power * new.square()
            sign = dot.sign_()
            # For a zero projection, 1 + sign is 1 on BOTH sides of a pair,
            # giving half of the usual analytic energy and zero first moment.
            mass = weighted.sum() - 0.5 * weighted.masked_fill(sign != 0, 0).sum()
            signed = weighted.mul_(sign)
            mean = torch.stack(((signed * fx).sum(), (signed * fy).sum())) / mass.clamp_min(EPS)
            weak = (mass <= EPS) | (mean.square().sum() <= EPS**2)
            next_center = torch.where(weak, center, mean)
            inactive.append(weak)
            shifts.append((next_center - center).square().sum())
            centers[k - 1] = next_center
        held.add_(torch.stack(inactive))
        # Re-sum once per sweep to limit drift in the Gauss-Seidel accumulator.
        residual = 1 - sum(gains)
        dual.add_(residual, alpha=_VMD["dual_step"])
        primal = (power * residual.square()).sum()
        shift = torch.stack(shifts).amax().sqrt()
        du, err, dc = torch.stack((update, primal, shift)).tolist()
        converged = (du <= _VMD["max_update_energy_ratio"]
                     and err <= _VMD["max_primal_energy_ratio"]
                     and dc <= _VMD["max_center_shift"])
        if converged:
            break
    flags = torch.stack(inactive).tolist()
    coords = torch.stack(centers).tolist()
    nearby = [
        [i + 1, j + 1]
        for i, (x, y0) in enumerate(coords)
        for j, (u, v) in enumerate(coords[:i])
        if min(hypot(x - u, y0 - v), hypot(x + u, y0 + v)) <= _VMD["nearby_centers"]
    ]
    diag = dict(iterations=it, converged=converged, stop="tolerance" if converged else "sweep_limit",
                update_energy_ratio=du, padded_primal_energy_ratio=err, max_center_shift=dc,
                centers_xy=coords, held_sweeps=held.tolist(), nearby_pairs=nearby,
                inactive_modes=[i for i, weak in enumerate(flags, 1) if weak],
                degenerate=any(flags) or bool(nearby))
    return gains, residual, diag


def _vmd(query, y):
    gains, error, diag = _vmd_fit(query)
    modes = [query._restore(query._spectrum * gain) for gain in gains]
    remainder = query._restore(query._spectrum * error)
    diag.update(_split_diagnostics(y, sum(modes), remainder))
    maps = {"VMD": sum(v.square() for v in modes[1:]).sqrt_(), "VMD_dc": modes[0].abs()}
    maps.update({f"VMD_m{i}": v.abs() for i, v in enumerate(modes[1:], 1)})
    maps["VMD_residual"] = remainder.abs()
    return maps, diag


def _tent_step(state, step):
    """Dilated [1/2,1,1/2] per axis. Dyadic cascades give a unit-peak tent."""
    for axis in (-1, -2):
        n = state.size(axis)
        if step * 2 >= n:
            # Sparse extrema can require dilation greater than the short side.
            ids = _reflected_indices(n, step, step, state.device)
            pair = state.index_select(axis, ids[:n]) + state.index_select(axis, ids[-n:])
        else:
            pad = (step, step, 0, 0) if axis == -1 else (0, 0, step, step)
            p = mirror_pad(state, *pad)
            pair = p.narrow(axis, 0, n) + p.narrow(axis, 2 * step, n)
            del p
        state = state + pair.mul_(0.5)
        del pair
    return state


def _extrema(x):
    # Duplicating the reflected neighbors of a 3x3 border window changes
    # neither its maximum nor its minimum, including on a singleton axis.
    hi = F.max_pool2d(x[None], 3, stride=1, padding=1)[0]
    lo = -F.max_pool2d(-x[None], 3, stride=1, padding=1)[0]
    nonflat = hi - lo > EPS
    mask = torch.stack(((hi == x) & nonflat, (lo == x) & nonflat))
    return mask, mask.sum(dim=(-2, -1)).tolist()


def _envelopes(x, mask, count):
    """Normalized tent interpolation, exact at extrema, never crossing x."""
    target = max(_BEMD["min_tent_radius"], _BEMD["spacing_multiplier"] * sqrt(x.numel() / min(count)))
    state = torch.cat((mask * x, mask.to(x.dtype)))
    radius = 1
    result = None
    while True:
        state = _tent_step(state, radius)
        radius *= 2
        if radius < target:
            continue
        values, weights = state[:2], state[2:]
        candidate = values / weights.clamp_min(EPS)
        if result is None:
            result = candidate
        else:
            result = torch.where(missing, candidate, result)
        missing = weights < _BEMD["min_tent_weight"]
        if not missing.any().item():
            break
        # At twice the longer side every original anchor has weight >= 1/4.
        if radius >= 2 * max(x.shape):
            raise ArithmeticError("tent interpolation has an uncovered pixel")
    result = torch.where(mask, x, _tent_step(result, 1) * 0.25)
    return torch.maximum(result[0], x), torch.minimum(result[1], x), radius


def _bemd_fit(y):
    remainder = y
    modes, stages = [], []
    for _ in range(_IMFS):
        x = remainder
        record = dict(sifts=0, largest_radius=0, update_energy_ratio=None)
        stages.append(record)
        for step in range(1, _BEMD["max_sifts"] + 1):
            mask, counts = _extrema(x)
            record["last_extrema"] = counts
            if min(counts) < _BEMD["min_extrema_each"]:
                record["stop"] = "insufficient_extrema"
                return modes, remainder, stages
            upper, lower, radius = _envelopes(x, mask, counts)
            mean = (upper + lower) * 0.5
            ratio = (mean.square().sum() / x.square().sum().clamp_min(EPS)).item()
            x = x - mean
            record.update(sifts=step, largest_radius=max(radius, record["largest_radius"]),
                          update_energy_ratio=ratio)
            if step >= _BEMD["min_sifts"] and ratio <= _BEMD["max_update_energy_ratio"]:
                record["stop"] = "tolerance"
                break
        else:
            record["stop"] = "sift_limit"
        if x.abs().amax().item() <= EPS:
            record["stop"] = "empty_mode"
            break
        modes.append(x)
        remainder = remainder - x
    return modes, remainder, stages


def _bemd(query, y):
    modes, remainder, stages = _bemd_fit(y)
    main = torch.zeros_like(y)
    maps = {"BEMD": main}
    for i in range(_IMFS):
        v = modes[i] if i < len(modes) else torch.zeros_like(y)
        main.addcmul_(v, v)
        maps[f"BEMD_m{i + 1}"] = v.abs()
    main.sqrt_()
    maps["BEMD_residual"] = remainder.abs()
    diag = _split_diagnostics(y, sum(modes), remainder)
    diag.update(iterations=sum(s["sifts"] for s in stages), extracted=len(modes),
                converged=bool(modes) and all(s["stop"] == "tolerance" for s in stages),
                degenerate=len(modes) < _IMFS, stages=stages,
                stop="mode_limit" if len(modes) == _IMFS else stages[-1]["stop"])
    return maps, diag


@torch.no_grad()
def compute(name: str, query: Spectral, ref=None):
    """Produce all predeclared responses and small, JSON-safe diagnostics."""
    if ref is not None:
        raise ValueError("S1/S2 accept a query only")
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError("expected FP32 RGB in CHW layout")
    spec = SPECS[name]
    y = _zero_mean(query.y).contiguous()
    peak = y.abs().amax().item()
    if not isfinite(peak):
        raise ValueError("non-finite input luminance")
    if peak == 0:
        return ({key: torch.zeros_like(y) for key in spec["outputs"]},
                dict(iterations=0, converged=None, degenerate=True, stop="constant",
                     reconstruction_max_abs=0.0, residual_energy_fraction=0.0))
    solver = {"LogGabor": _log_gabor, "VMD": _vmd, "BEMD": _bemd}[name]
    maps, diag = solver(query, y)
    return {key: maps[key].contiguous() for key in spec["outputs"]}, diag
