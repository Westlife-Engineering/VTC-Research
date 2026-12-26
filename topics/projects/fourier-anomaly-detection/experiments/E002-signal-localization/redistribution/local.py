"""Local spectral concentration of the Q11 or Laplacian energy response. See LOCAL.md."""
from __future__ import annotations

from functools import lru_cache

import torch

from explore import context, placement
from signalops.spectral import Spectral, _conjugate_weights, _window_grid


WINDOW, STRIDE, SEED = 32, 16, 42
assert (WINDOW, STRIDE, SEED) == (context.WINDOW, context.CELL, context.SEED)
SOURCES = {'Phase': 'Q11', 'Lap': 'FLapEnergy'}
READOUTS = ('Low', 'Shuffle', 'DC', 'RMS', 'Fraction')
CONTROLS = ('FLapEnergy',)
PACKETS = tuple(tuple('D' + tag + key for key in READOUTS) for tag in SOURCES) + (CONTROLS,)
DIAG_FIELDS = (
    'windows', 'nonzero', 'corr_valid', 'rms_mean', 'rms_std', 'rms_max', 'low_mean',
    'shuffle_mean', 'dc_mean', 'fraction_mean', 'fraction_std', 'shuffle_fraction_mean',
    'dc_fraction_mean', 'low_ac_fraction_mean', 'corr_rms_fraction', 'parseval_max_rel',
)


def _spec(tag, key):
    src, prefix = SOURCES[tag], 'D' + tag
    controls = [src]
    if key == 'Low':
        controls.extend(prefix + other for other in READOUTS if other != key)
    if tag == 'Phase':
        controls.append('DLap' + key)
    return dict(k=0, controls=controls, setup=dict(
        version='local_response_v1', dtype='FP32', input=src, readout=key,
        window_px=WINDOW, stride_px=STRIDE, grid='upper left, reflect right/bottom',
        taper='rectangular', center=False, fft='ortho rfft2, full-spectrum power',
        low='DC plus radial AC < 1/8 cycle per input pixel', ac_bins=44,
        shuffled='PCG64 permutation of 510 conjugate pairs, self-conjugate bins fixed',
        seed=SEED, total='spatial Parseval, power-of-two scaling and per-axis reductions',
        zero='all readouts zero for an all-zero window', fill='uniform overlap mean'))


SPECS = {'D' + tag + key: _spec(tag, key) for tag in SOURCES for key in READOUTS}
SPECS['FLapEnergy'] = placement.SPECS['FLapEnergy']


@lru_cache(maxsize=16)
def _ac_weights(shuffled: bool, device: torch.device):
    """Only AC. Both masks share the DC energy computed directly from the spatial mean."""
    if shuffled:
        # Same permutation and low-band labels as the existing 32x32 context control.
        selected = torch.tensor(context._scrambled_labels()[:, :WINDOW//2+1] == 0, device=device)
    else:
        iy = torch.arange(WINDOW, device=device)
        ix = torch.arange(WINDOW//2+1, device=device)
        r2 = torch.minimum(iy, WINDOW-iy)[:, None].square() + ix.square()
        selected = (r2 > 0) & (r2 < (WINDOW//8)**2)
    return selected * _conjugate_weights(WINDOW, device, torch.float32)


def _positive_or_one(x):
    return torch.where(x > 0, x, 1.0)


def _window_scale(peak):
    """Largest power of two <= a positive peak. Keep zeros zero, also for tiny inputs."""
    mantissa, _ = torch.frexp(peak)
    return peak / _positive_or_one(2 * mantissa)


def _correlation(rms, fraction, valid):
    """Pearson over nonempty windows. Constant inputs have no defined correlation."""
    n = valid.sum()

    def centered(x):
        # Subtract an observed value first so a constant grid has exactly zero variance.
        x = torch.where(valid, x - x.amax(), 0.0)
        return torch.where(valid, x - x.sum() / n.clamp_min(1), 0.0)

    x = centered(rms / _positive_or_one(rms.amax()))
    y = centered(fraction)
    den = x.square().sum().sqrt() * y.square().sum().sqrt()
    defined = (n > 1) & (den > 0)
    corr = ((x * y).sum() / _positive_or_one(den)).clamp(-1, 1)
    return torch.where(defined, corr, 0.0), defined


def _statistics(values, valid, dc, shuffle, ac, parseval):
    rms, fraction = values['RMS'], values['Fraction']
    corr, defined = _correlation(rms, fraction, valid)
    stats = dict(
        nonzero=valid.sum(), corr_valid=defined, rms_mean=rms.mean(), rms_std=rms.std(correction=0),
        rms_max=rms.amax(), low_mean=values['Low'].mean(), shuffle_mean=values['Shuffle'].mean(),
        dc_mean=values['DC'].mean(), fraction_mean=fraction.mean(),
        fraction_std=fraction.std(correction=0), shuffle_fraction_mean=shuffle.mean(),
        dc_fraction_mean=dc.mean(), low_ac_fraction_mean=ac.mean(),
        corr_rms_fraction=corr, parseval_max_rel=parseval)
    # These local grids contain far fewer than 2**24 windows. One transfer per source.
    result = dict(windows=rms.numel(), **dict(zip(stats, torch.stack(list(stats.values())).tolist())))
    result['nonzero'] = int(result['nonzero'])
    result['corr_valid'] = int(result['corr_valid'])
    return result


def _grid(response, need, diagnostics=False):
    """Score the overlapping windows before fill. Input is a nonnegative energy map."""
    want = set(READOUTS) if diagnostics else need
    patches = _window_grid(response, WINDOW)
    dims = (-2, -1)
    peak = patches.amax(dims)
    scale = _window_scale(peak)
    unit = patches / _positive_or_one(scale)[..., None, None]
    total = unit.square().sum(-1).sum(-1)
    safe = _positive_or_one(total)
    values = {}
    if want - {'Fraction'}:
        rms = scale * (total / WINDOW**2).sqrt()
        if 'RMS' in want:
            values['RMS'] = rms
    if want - {'RMS'}:
        # Both DC and total have exact spatial formulas. No centering or Hann taper.
        dc = (unit.mean(-1).mean(-1).square() * WINDOW**2 / safe).clamp_max(1)
        if 'DC' in want:
            values['DC'] = rms * dc
    if want.intersection(('Low', 'Shuffle', 'Fraction')):
        z = torch.fft.rfft2(unit, norm='ortho')
        power = z.real.square().add_(z.imag.square())
        del z, unit
        # Use a separate reduction per mask in packets and in the timed single-arm path.
        if want.intersection(('Low', 'Fraction')):
            ac = (power * _ac_weights(False, response.device)).sum(dims) / safe
            fraction = (dc + ac).clamp_max(1)
            if 'Low' in want:
                values['Low'] = rms * fraction
            if 'Fraction' in want:
                values['Fraction'] = fraction
        if 'Shuffle' in want:
            scrambled = (power * _ac_weights(True, response.device)).sum(dims) / safe
            shuffle = (dc + scrambled).clamp_max(1)
            values['Shuffle'] = rms * shuffle
    stats = {}
    if diagnostics:
        weights = _conjugate_weights(WINDOW, response.device, response.dtype)
        residual = ((power * weights).sum(dims) - total).abs() / safe
        stats = _statistics(values, peak > 0, dc, shuffle, ac, residual.amax())
    return {key: values[key] for key in need}, stats


@torch.no_grad()
def compute(names: list[str], query: Spectral, *, diagnostics=True):
    """Return only requested FP32 maps, plus blind per-source summaries in quality mode."""
    want = set(names)
    if not want or len(want) != len(names) or not want <= SPECS.keys():
        raise ValueError('Expected distinct local response method names')
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError('Expected an FP32 RGB tensor in CHW order')
    maps, diag = {}, {}
    for tag, source in SOURCES.items():
        group = {m: SPECS[m]['setup']['readout'] for m in names if m.startswith('D' + tag)}
        if not group and source not in want:
            continue
        if tag == 'Phase':
            response = query.maps({'Q11'})['Q11']
        else:
            response = placement.compute(['FLapEnergy'], query, diagnostics=False)[0]['FLapEnergy']
            if source in want:
                maps[source] = response
        if group:
            values, summary = _grid(response, set(group.values()), diagnostics)
            for m, key in group.items():
                maps[m] = query.fill(values[key], WINDOW).contiguous()
            diag.update({'d_' + tag.lower() + '_' + key: v for key, v in summary.items()})
    return {m: maps[m] for m in names}, diag
