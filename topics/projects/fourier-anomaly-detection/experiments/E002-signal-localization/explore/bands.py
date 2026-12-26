"""Query-only amplitude and window-power experiments for E002."""

from __future__ import annotations

import torch

from signalops.spectral import (
    EPS, Spectral, _bands, _conjugate_weights, _frequency, _zero_mean, mirror_pad,
)


_WINDOW = 32
_PAD = 4
_AMP = dict(
    source="Q11", spectrum="ortho rfft2", mirror_px=32, support_gt=EPS,
    edges_cpp=[1 / 32, 1 / 8, 1 / 4], include_padded_dc=True,
    band_scale="two-sided RMS on active bins", smooth_energy_sigma=2,
)
_POWER = dict(source="Q15", hann_window=_WINDOW, stride=_WINDOW // 2,
              bands="Q08 b1,b2,b3", fill="uniform overlap mean")
_GRID = dict(
    **_POWER, envelope="log1p(P / grid_mean(P)) or zero",
    center="per channel before reflection", mirror_cells=_PAD,
    spectrum="ortho rfft2", support_gt=EPS, pooling="mean squared inverse",
)
SPECS = {
    "FRawMasked": dict(k=0, controls=["Q11_original", "Q11"],
                       setup=dict(**_AMP, amplitude="A")),
    "FBandBalance": dict(k=0, controls=["FRawMasked", "Q11", "Q12", "Q02", "Q19"],
                         setup=dict(**_AMP, amplitude="A / band_scale")),
    "FBandFlat": dict(k=0, controls=["FRawMasked", "Q11", "Q12", "Q02", "Q19"],
                      setup=dict(**_AMP, amplitude="band_scale")),
    "FKurtosis": dict(
        k=0, controls=["Q15", "Q15_mean", "Q15_b1", "Q15_b2", "Q15_b3", "Q19"],
        setup=dict(**_POWER, statistic="mean(U^2) / mean(U)^2, U=P/max(P)",
                   empty="exclude, all empty gives zero", ties="lowest index",
                   response="selected raw power", legacy_eps=EPS,
                   diagnostic_amplitude_factors=[0.5, 2.0]),
    ),
    "FPowerTotal": dict(k=0, controls=["Q15", "Q15_mean"],
                        setup=dict(**_GRID, channels="sum before log", whiten=False)),
    "FPowerBands": dict(k=0, controls=["FPowerTotal", "Q15"],
                        setup=dict(**_GRID, channels="three bands", whiten=False)),
    "FPowerTotalPhase": dict(k=0, controls=["FPowerTotal", "Q11", "Q15"],
                             setup=dict(**_GRID, channels="sum before log", whiten=True)),
    "FPowerBandsPhase": dict(
        k=0, controls=["FPowerBands", "FPowerTotalPhase", "Q11", "Q15", "Q02", "Q19"],
        setup=dict(**_GRID, channels="three bands", whiten=True),
    ),
}
_AMPLITUDE_NAMES = {"FRawMasked", "FBandBalance", "FBandFlat"}
_GRID_PAIRS = (("FPowerTotal", "FPowerTotalPhase"), ("FPowerBands", "FPowerBandsPhase"))


def _nonzero(x: torch.Tensor) -> torch.Tensor:
    """Replace zero denominators only, leaving even weak positive signals intact."""
    return torch.where(x > 0, x, 1.0)


def _amplitude(want, query, maps, diag):
    spectrum = query._spectrum
    amplitude = spectrum.abs()
    active = amplitude > EPS
    masked = spectrum.masked_fill(~active, 0)

    def restore(coefficients):
        return query.gauss(query._restore(coefficients).square(), 2)

    h, w = query._fft_shape
    weights = _conjugate_weights(w, amplitude.device, amplitude.dtype)
    if diag is not None:
        diag["f_amp_active_bins"] = (active * weights).sum().long()
        diag["f_amp_total_bins"] = h * w
    if "FRawMasked" in want:
        maps["FRawMasked"] = restore(masked)
    if want.isdisjoint(("FBandBalance", "FBandFlat")):
        return

    _, _, r2 = _frequency(h, w, amplitude.device, amplitude.dtype)
    weighted_energy = amplitude.square() * weights
    scale = torch.zeros_like(amplitude)
    for b, band in enumerate((r2 < (1 / 32) ** 2, *_bands(r2))):
        selected = band & active
        count = (selected * weights).sum()
        energy = (selected * weighted_energy).sum()
        rms = (energy / count.clamp_min(1)).sqrt()
        if diag is not None:
            diag[f"f_amp_b{b}_bins"] = count.long()
            diag[f"f_amp_b{b}_energy"] = energy
            diag[f"f_amp_b{b}_rms"] = rms
        scale = torch.where(selected, rms, scale)
    if "FBandBalance" in want:
        maps["FBandBalance"] = restore(masked / _nonzero(scale))
    if "FBandFlat" in want:
        maps["FBandFlat"] = restore((masked / amplitude.clamp_min(EPS)) * scale)


def _unit_free(flat):
    scaled = flat / _nonzero(flat.amax(dim=1, keepdim=True))
    return scaled.square().mean(dim=1) / _nonzero(scaled.mean(dim=1).square())


def _dispersion(flat):
    """Return legacy and unit-free moments. Empty bands have unit-free score zero."""
    mean2 = flat.mean(dim=1).square()
    legacy = flat.square().mean(dim=1) / (mean2 + EPS)
    return legacy, _unit_free(flat)


def _kurtosis(power, means, diag):
    flat = power.flatten(1)
    if diag is None:
        return power.index_select(0,_unit_free(flat).argmax().reshape(1))[0]
    old, new = _dispersion(flat)
    index = new.argmax()
    # Zero is a diagnostic sentinel. On a wholly empty grid every map is zero.
    winner = torch.where(new.max() > 0, index + 1, 0)
    diag["f_kurt_q15_band"] = old.argmax() + 1
    diag["f_kurt_mean_band"] = means.argmax() + 1
    diag["f_kurt_new_band"] = winner
    diag["f_kurt_changed"] = (winner > 0) & (winner != old.argmax() + 1)
    retention = means.square() / (means.square() + EPS)
    for b in range(3):
        diag[f"f_kurt_b{b+1}_q15"] = old[b]
        diag[f"f_kurt_b{b+1}_new"] = new[b]
        diag[f"f_kurt_b{b+1}_eps_retained"] = retention[b]
    # Scaling the amplitude by c changes the power by c². No requantization.
    for suffix, factor in (("half", 0.25), ("double", 4.0)):
        scaled_old, scaled_new = _dispersion(flat * factor)
        scaled_band = torch.where(scaled_new.max() > 0, scaled_new.argmax() + 1, 0)
        diag[f"f_kurt_{suffix}_q15_band"] = scaled_old.argmax() + 1
        diag[f"f_kurt_{suffix}_new_band"] = scaled_band
        diag[f"f_kurt_{suffix}_same"] = scaled_band == winner
        diag[f"f_kurt_{suffix}_max_abs_error"] = (scaled_new - new).abs().max()
    return power.index_select(0, index.reshape(1))[0]


def _grid(want, query, power, maps, diag):
    for raw, phase in _GRID_PAIRS:
        if want.isdisjoint((raw, phase)):
            continue
        total = raw == "FPowerTotal"
        p = power.sum(dim=0, keepdim=True) if total else power
        mean = p.mean(dim=(-2, -1), keepdim=True)
        centered = _zero_mean(torch.log1p(p / _nonzero(mean)))
        padded = mirror_pad(centered, _PAD, _PAD, _PAD, _PAD)
        shape = padded.shape[-2:]
        spectrum = torch.fft.rfft2(padded, norm="ortho")
        amplitude = spectrum.abs()
        active = amplitude > EPS
        masked = spectrum.masked_fill(~active, 0)
        label = "total" if total else "bands"
        if diag is not None:
            diag[f"f_power_{label}_active_half_bins"] = active.sum()
            diag[f"f_power_{label}_half_bins"] = active.numel()
        for name in (raw, phase):
            if name not in want:
                continue
            coefficients = masked if name == raw else masked / amplitude.clamp_min(EPS)
            inverse = torch.fft.irfft2(coefficients, s=shape, norm="ortho")
            response = inverse[:, _PAD:-_PAD, _PAD:-_PAD].square().mean(dim=0)
            maps[name] = query.fill(response, _WINDOW)


def _power(want, query, maps, diag):
    power = query.power(_WINDOW)
    if diag is None:
        if "FKurtosis" in want:
            maps["FKurtosis"] = query.fill(_kurtosis(power, None, None), _WINDOW)
        _grid(want, query, power, maps, None)
        return
    flat = power.flatten(1)
    means = flat.mean(dim=1)
    maxima = flat.amax(dim=1)
    empty = (flat == 0).sum(dim=1)
    diag["f_power_rows"], diag["f_power_cols"] = power.shape[-2:]
    diag["f_power_windows"] = flat.shape[1]
    diag["f_power_empty_windows"] = (flat.sum(dim=0) == 0).sum()
    for b in range(3):
        diag[f"f_power_b{b+1}_mean"] = means[b]
        diag[f"f_power_b{b+1}_max"] = maxima[b]
        diag[f"f_power_b{b+1}_empty"] = empty[b]
    if "FKurtosis" in want:
        maps["FKurtosis"] = query.fill(_kurtosis(power, means, diag), _WINDOW)
    _grid(want, query, power, maps, diag)


def _scalars(diag):
    """Copy same-dtype scalar groups at once to keep counts exact and JSON-native."""
    values = {}
    groups = {}
    for key, value in diag.items():
        if isinstance(value, torch.Tensor):
            groups.setdefault(value.dtype, {})[key] = value
        else:
            values[key] = value
    for group in groups.values():
        values.update(zip(group, torch.stack(list(group.values())).tolist()))
    return values


@torch.no_grad()
def compute(names: list[str], query: Spectral, *, diagnostics=True) -> tuple[dict[str, torch.Tensor], dict]:
    """Compute the requested arms for one effective-resolution RGB query."""
    want = set(names)
    if not want or len(want) != len(names) or not want.issubset(SPECS):
        raise ValueError(f"Expected distinct nonempty bands method names, got {names!r}")
    maps, diag = {}, ({} if diagnostics else None)
    if want & _AMPLITUDE_NAMES:
        _amplitude(want, query, maps, diag)
    if want - _AMPLITUDE_NAMES:
        _power(want, query, maps, diag)
    return {name: maps[name] for name in names}, _scalars(diag) if diagnostics else {}
