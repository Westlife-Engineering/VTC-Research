"""Single-query, fixed-budget BEMD ablations and Fourier controls."""
from __future__ import annotations

from math import isfinite

import torch

from expansion import modes
from signalops.spectral import EPS, Spectral, _conjugate_weights, _zero_mean, mirror_pad


_RADII = (4, 8, 16)
_K = modes._IMFS
_E = "sqrt(sum of squared signed modes)"
_S = "absolute value of sum of signed modes"
_BASE = {k: v for k, v in modes._BEMD.items() if k not in ("primary", "residual")}
_TENT = dict(**modes._COMMON, solver="successive unit-sum separable tents",
             radii=list(_RADII), details="current remainder minus lowpass")
_FFT = dict(**modes._FFT, eps=EPS)
_WHITE = dict(**_FFT, center="subtract spatial mean before extension", weak="zero")


def _spec(family, readout, *controls, **settings):
    base = _TENT if family == "tent" else _BASE
    setup = dict(base, family=family, readout=readout, missing="zero", **settings)
    if family == "one":
        setup.update(min_sifts=1, max_sifts=1, max_update_energy_ratio=None)
    if family == "long":
        setup.update(max_sifts=16)
    return dict(k=0, controls=list(controls), setup=setup)


SPECS = {
    "BFull": _spec("full", _E, "BOne", "TentE", "BFirst", "BFullAbs", "BFft", "BPhase"),
    "BFullAbs": _spec("full", _S, "BOneAbs", "TentAbs"),
    "BFirst": _spec("full", _E, "BOne", source="first sift at each accepted mode's original input"),
    "BPhase": _spec("full", _E, fft=dict(**_FFT, center_modes=False,
                    phase="centered Y", weak="retain original complex mode coefficient")),
    "BFft": _spec("full", _E, "BPhase", fft=dict(**_FFT, center_modes=False, phase="unchanged")),
    "BOne": _spec("one", _E, "TentE", "BOneAbs"),
    "BOneAbs": _spec("one", _S, "TentAbs"),
    "TentE": _spec("tent", _E, "TentAbs"),
    "TentAbs": _spec("tent", _S),
    "BLong": _spec("long", _E, "BFull", sensitivity_only=True),
    "BWhiteEach": _spec("full", "mean of three white-mode squares",
                        "BWhiteSum", "BFullSmooth", "TentWhite", fft=_WHITE, sigma=2),
    "BWhiteSum": _spec("full", "square of whitened mode sum", "BHighSmooth", fft=_WHITE, sigma=2),
    "BFullSmooth": _spec("full", "mean of three raw mode squares", "BHighSmooth", "BFull", sigma=2),
    "BHighSmooth": _spec("full", "square of raw mode sum", sigma=2),
    "TentWhite": _spec("tent", "mean of three white-mode squares", fft=_WHITE, sigma=2),
}


def _variant(y, limit, audit):
    """Only change the iteration budget. Never patch the shared solver or its settings."""
    cfg = modes._BEMD
    components, remainder, stages = [], y, []
    for _ in range(_K):
        x = remainder
        stage = dict(sifts=0, largest_radius=0, update_energy_ratio=None)
        stages.append(stage)
        for step in range(1, limit + 1):
            mask, counts = modes._extrema(x)
            stage["last_extrema"] = counts
            if min(counts) < cfg["min_extrema_each"]:
                stage["stop"] = "insufficient_extrema"
                return components, remainder, stages
            upper, lower, radius = modes._envelopes(x, mask, counts)
            correction = (upper + lower) * 0.5
            ratio = None
            if audit or limit != 1:
                ratio = (correction.square().sum() / x.square().sum().clamp_min(EPS)).item()
            x = x - correction
            stage.update(sifts=step, largest_radius=max(radius, stage["largest_radius"]),
                         update_energy_ratio=ratio)
            if limit == 1:
                stage["stop"] = "single_pass"
                break
            if step >= cfg["min_sifts"] and ratio <= cfg["max_update_energy_ratio"]:
                stage["stop"] = "tolerance"
                break
        else:
            stage["stop"] = "sift_limit"
        if x.abs().amax().item() <= EPS:
            stage["stop"] = "empty_mode"
            break
        components.append(x)
        remainder = remainder - x
    return components, remainder, stages


def _first(y, components):
    """Replay the first update only at inputs accepted by the complete decomposition."""
    remainder = y
    for i in range(len(components)):
        if i:
            remainder = remainder - components[i-1]
        mask, counts = modes._extrema(remainder)
        upper, lower, _ = modes._envelopes(remainder, mask, counts)
        yield remainder - (upper + lower) * 0.5


def _tents(y):
    remainder, details = y, []
    for radius in _RADII:
        low, step = remainder, 1
        while step < radius:
            low = modes._tent_step(low, step) * 0.25
            step *= 2
        details.append(remainder - low)
        remainder = low
    return details, remainder


def _energy(y, components):
    energy = torch.zeros_like(y)
    for v in components:
        energy.addcmul_(v, v)
    return energy


def _spectrum(x):
    return torch.fft.rfft2(mirror_pad(x, 32, 32, 32, 32), norm="ortho")


def _white(query, x):
    spectrum = _spectrum(_zero_mean(x))
    amplitude = spectrum.abs()
    phase = (spectrum / amplitude.clamp_min(EPS)).masked_fill(amplitude <= EPS, 0)
    return query._restore(phase)


def _fit_audit(diag, key, y, components, remainder, stages):
    base = f"b_{key}_"
    split = modes._split_diagnostics(y, sum(components), remainder)
    diag.update({base+k: v for k, v in split.items()})
    if key == "tent":
        return
    limits = sum(s["stop"] == "sift_limit" for s in stages)
    converged = None if not stages or key == "one" else (
        bool(components) and all(s["stop"] == "tolerance" for s in stages)
    )
    status = "mode_limit" if len(components) == _K else (stages[-1]["stop"] if stages else "constant")
    diag.update({
        base+"iterations": sum(s["sifts"] for s in stages),
        base+"extracted": len(components), base+"converged": converged,
        base+"degenerate": len(components) < _K, base+"sift_limit": bool(limits),
        base+"limit_modes": limits, base+"stop": status,
    })
    for j in range(_K):
        s = stages[j] if j < len(stages) else {}
        prefix = base+f"m{j+1}_"
        high, low = s.get("last_extrema", (0, 0))
        diag.update({
            prefix+"stop": s.get("stop", "not_run"), prefix+"sifts": s.get("sifts", 0),
            prefix+"ratio": s.get("update_energy_ratio"), prefix+"maxima": high,
            prefix+"minima": low, prefix+"largest_radius": s.get("largest_radius", 0),
        })


def _phase_controls(want, query, y, components, maps, diag):
    """The two paths differ only in the phase of source-supported coefficients."""
    swap, direct = "BPhase" in want, "BFft" in want
    if swap:
        source = query._spectrum
        amplitude = source.abs()
        weak = amplitude <= EPS
        unit = source / amplitude.clamp_min(EPS)
        swapped = torch.zeros_like(y)
    if direct:
        roundtrip = torch.zeros_like(y)
    if diag is not None and swap:
        h, w = query._fft_shape
        weight = _conjugate_weights(w, y.device, y.dtype)
        diag["b_phase_total_bins"] = h*w
        diag["b_phase_fallback_bins"] = int((weight*weak).sum().item())
    measurements = []
    for v in components:
        spectrum = _spectrum(v)
        if direct:
            recovered = query._restore(spectrum)
            roundtrip.addcmul_(recovered, recovered)
            if diag is not None:
                measurements.append((recovered-v).abs().amax())
            del recovered
        if swap:
            magnitude = spectrum.abs()
            replaced = torch.where(weak, spectrum, unit*magnitude)
            recovered = query._restore(replaced)
            swapped.addcmul_(recovered, recovered)
            if diag is not None:
                power = magnitude.square() * weight
                difference = (replaced.abs() - magnitude).abs()
                measurements.extend((power.sum(), (power*weak).sum(), difference.amax(),
                                     (difference / magnitude.clamp_min(EPS)).amax()))
                del power, difference
            del magnitude, replaced, recovered
        del spectrum
    if swap:
        maps["BPhase"] = swapped.sqrt_()
    if direct:
        maps["BFft"] = roundtrip.sqrt_()
    if diag is None:
        return
    values = iter(torch.stack(measurements).tolist() if measurements else [])
    for i in range(1, _K+1):
        if direct:
            diag[f"b_fft_m{i}_max_abs"] = next(values, 0.)
        if swap:
            for name in ("total_energy", "fallback_energy", "magnitude_max_abs", "magnitude_max_rel"):
                diag[f"b_phase_m{i}_{name}"] = next(values, 0.)
    if direct:
        baseline = maps["BFull"] if "BFull" in maps else _energy(y, components).sqrt_()
        diag["b_fft_response_max_abs"] = float((maps["BFft"]-baseline).abs().amax())
        diag["b_fft_max_abs"] = max(diag[f"b_fft_m{i}_max_abs"] for i in (1, 2, 3))
    if swap:
        for name, reducer in (("total_energy", sum), ("fallback_energy", sum),
                              ("magnitude_max_abs", max), ("magnitude_max_rel", max)):
            diag[f"b_phase_{name}"] = reducer(diag[f"b_phase_m{i}_{name}"] for i in (1, 2, 3))
        total = diag["b_phase_total_energy"]
        diag["b_phase_fallback_fraction"] = diag["b_phase_fallback_energy"]/total if total > 0 else 0.


def _readout(want, query, y, components, maps, energy_name, abs_name, white_name):
    if energy_name in want or "BFullSmooth" in want:
        energy = _energy(y, components)
        if "BFullSmooth" in want:
            maps["BFullSmooth"] = query.gauss(energy / _K, 2)
        if energy_name in want:
            maps[energy_name] = energy.sqrt_()
    if not want.isdisjoint((abs_name, "BHighSmooth", "BWhiteSum")):
        signed = sum(components) if components else torch.zeros_like(y)
        if abs_name in want:
            maps[abs_name] = signed.abs()
        if "BHighSmooth" in want:
            maps["BHighSmooth"] = query.gauss(signed.square(), 2)
        if "BWhiteSum" in want:
            maps["BWhiteSum"] = query.gauss(_white(query, signed).square(), 2)
    if white_name in want:
        white = _energy(y, (_white(query, v) for v in components))
        maps[white_name] = query.gauss(white / _K, 2)


@torch.no_grad()
def compute(names: list[str], query: Spectral, *, diagnostics=True):
    """Compute only requested responses. The BFull source is the original E002 solver."""
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError(f"Expected distinct sifting method names, got {names!r}")
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError("expected FP32 RGB in CHW layout")
    y = _zero_mean(query.y).contiguous()
    peak = y.abs().amax().item()
    if not isfinite(peak):
        raise ValueError("non-finite input luminance")
    maps, diag = {}, {} if diagnostics else None
    for family in ("full", "one", "tent", "long"):
        want = {m for m in names if SPECS[m]["setup"]["family"] == family}
        if not want:
            continue
        if family == "tent":
            components, remainder = _tents(y)
            stages = []
        elif peak == 0:
            components, remainder, stages = [], y, []
        elif family == "full":
            components, remainder, stages = modes._bemd_fit(y)
        else:
            components, remainder, stages = _variant(y, 1 if family == "one" else 16, diagnostics)
        if diagnostics:
            _fit_audit(diag, family, y, components, remainder, stages)
        if family == "full":
            _readout(want, query, y, components, maps, "BFull", "BFullAbs", "BWhiteEach")
            if "BFirst" in want:
                maps["BFirst"] = _energy(y, _first(y, components)).sqrt_()
            if want & {"BPhase", "BFft"}:
                _phase_controls(want, query, y, components, maps, diag)
        elif family == "tent":
            _readout(want, query, y, components, maps, "TentE", "TentAbs", "TentWhite")
        elif family == "one":
            _readout(want, query, y, components, maps, "BOne", "BOneAbs", None)
        else:
            maps["BLong"] = _energy(y, components).sqrt_()
        del components, remainder
    return {m: maps[m].contiguous() for m in names}, diag or {}
