"""Relative phase between the two parts of Q11, alone and in a fixed chroma blend."""
from __future__ import annotations

from functools import lru_cache

import torch

from explore import placement
from signalops.spectral import EPS, Spectral, gauss


CONTROLS = ('FLapEnergy', 'FLapChromaSum', 'FPhaseChromaSum')
SINGLES = ('IIncoherent', 'IFlip', 'ILow', 'IHigh')
FUSIONS = {source + 'Chroma' + mode: (source, mode)
           for mode in ('Sum', 'Fixed') for source in SINGLES[:2]}
PACKETS = (CONTROLS, SINGLES, tuple(FUSIONS))


def _spec(controls, **setup):
    return dict(k=0, controls=controls, setup=dict(
        version='interference_v1', dtype='FP32', eps=EPS, input='Q11 signed inverse',
        pad=32, orthonormal=True, cutoff_cpp=1/4, low='radius < cutoff, including padded DC',
        high='full signed inverse minus low', energy_blur=2, **setup))


SPECS = {name: dict(placement.SPECS[name]) for name in CONTROLS}
SPECS['FPhaseChromaSum']['controls'] = [*SPECS['FPhaseChromaSum']['controls'], *FUSIONS]
SPECS.update({
    'IIncoherent': _spec(['Q11', 'IFlip', 'ILow', 'IHigh', 'FLapEnergy'], energy='u^2 + v^2'),
    'IFlip': _spec(['Q11', 'ILow', 'IHigh', 'FLapEnergy'], energy='(u-v)^2'),
    'ILow': _spec(['Q11'], energy='u^2', diagnostic=True),
    'IHigh': _spec(['Q11', 'ILow'], energy='v^2', diagnostic=True),
})
for name, (source, mode) in FUSIONS.items():
    controls = [source, 'Q06', 'FLapChromaSum']
    if source == 'IIncoherent':
        controls.append('IFlipChroma' + mode)
    if mode == 'Fixed':
        controls.append(source + 'ChromaSum')
    SPECS[name] = _spec(controls, inputs=[source, 'Q06'], operator='arithmetic mean',
                        normalization='per-map RMS' if mode == 'Sum' else 'Q11 RMS and Q06 RMS')


@lru_cache(maxsize=8)
def _low_mask(h: int, w: int, device: torch.device):
    """Exact 1/4-cycle boundary in the padded rFFT grid, including oblique lattice points."""
    row = torch.arange(h, device=device)
    fy = torch.minimum(row, h-row) * w
    fx = torch.arange(w//2+1, device=device) * h
    return 16 * (fy[:, None].square() + fx.square()) < (h*w)**2


def _rms(x):
    return x.square().mean().sqrt()


def _diagnostics(maps, u, v):
    positive, zero, negative = maps['Q11'], maps['IIncoherent'], maps['IFlip']
    cross = gauss(2 * u * v, 2)
    rms0, rms_cross = _rms(zero), _rms(cross)
    stats = dict(
        i_low_mean=maps['ILow'].mean(), i_high_mean=maps['IHigh'].mean(),
        i_phase_rms=_rms(positive), i_incoherent_rms=rms0, i_flip_rms=_rms(negative),
        i_cross_mean=cross.mean(), i_cross_abs_mean=cross.abs().mean(), i_cross_rms=rms_cross,
        i_cross_ratio=rms_cross / rms0.clamp_min(EPS),
        i_midpoint_max_abs=(zero - (positive + negative)*0.5).abs().amax(),
        i_bands_max_abs=(zero - (maps['ILow'] + maps['IHigh'])).abs().amax(),
        i_cross_max_abs=(cross - (positive - negative)*0.5).abs().amax())
    return dict(zip(stats, torch.stack(list(stats.values())).tolist()))


def _split(query, need, diagnostics):
    """Restore Q11 without re-summing bands. Only one additional inverse for the split."""
    phase = placement.normalize(query._spectrum)
    mask = _low_mask(*query._fft_shape, phase.device)
    u = query._restore(phase.masked_fill(~mask, 0))
    if not diagnostics and need == {'ILow'}:
        return {'ILow': placement.energy(u)}, {}
    p = query._restore(phase)
    v = p - u
    maps = {}
    if diagnostics or 'Q11' in need:
        maps['Q11'] = placement.energy(p)
    if diagnostics or 'IIncoherent' in need:
        maps['IIncoherent'] = gauss(u.square() + v.square(), 2)
    if diagnostics or 'IFlip' in need:
        maps['IFlip'] = placement.energy(u - v)
    if diagnostics or 'ILow' in need:
        maps['ILow'] = placement.energy(u)
    if diagnostics or 'IHigh' in need:
        maps['IHigh'] = placement.energy(v)
    diag = _diagnostics(maps, u, v) if diagnostics else {}
    return maps, diag


@torch.no_grad()
def compute(names: list[str], query: Spectral, *, diagnostics=True):
    """One current-resolution query, with no references or access to the window scorer."""
    want = set(names)
    if not want or len(want) != len(names) or not want <= SPECS.keys():
        raise ValueError('Expected distinct interference method names')
    if query.rgb.dtype != torch.float32 or query.rgb.ndim != 3 or query.rgb.shape[0] != 3:
        raise ValueError('Expected an FP32 RGB tensor in CHW order')
    controls = [name for name in names if name in CONTROLS]
    maps, diag = placement.compute(controls, query, diagnostics=False) if controls else ({}, {})
    if len(controls) < len(names):
        blend = {name: FUSIONS[name] for name in names if name in FUSIONS}
        need = want.intersection(SINGLES)
        need.update(source for source, _ in blend.values())
        if any(mode == 'Fixed' for _, mode in blend.values()):
            need.add('Q11')
        split, diag = _split(query, need, diagnostics)
        maps.update(split)
        if blend:
            chroma = query.maps({'Q06'})['Q06']
            for name, (source, mode) in blend.items():
                if mode == 'Sum':
                    maps[name] = placement.blend(maps[source], chroma, 'Sum')
                else:
                    x = maps[source] / _rms(maps['Q11']).clamp_min(EPS)
                    y = chroma / _rms(chroma).clamp_min(EPS)
                    maps[name] = (x+y) * 0.5
    return {name: maps[name].contiguous() for name in names}, diag
