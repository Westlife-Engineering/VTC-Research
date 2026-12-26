"""Harmonic readouts at the direction of maximal joint amplitude. See AXIS.md."""
from __future__ import annotations

from math import isfinite

import torch

from expansion.modes import _ANGLES, _log_bank
from harmonics import local
from signalops.spectral import Spectral, _zero_mean, mirror_pad


_SOURCE = {
    'AxisPhase': 'Harmonic',
    'AxisShift': 'HarmonicShift',
    'AxisOne': 'HarmonicOne',
    'AxisThree': 'HarmonicThree',
    'AxisCoherent': 'HarmonicCoherent',
    'AxisWeight': 'HarmonicWeight',
}
NAMES = tuple(_SOURCE)


@torch.no_grad()
def compute(names, q: Spectral) -> dict[str, torch.Tensor]:
    """Return FP32 HW maps in request order, with a common amplitude-only direction."""
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= _SOURCE.keys():
        raise ValueError('expected distinct axis readouts')
    if (q.rgb.dtype != torch.float32 or q.rgb.ndim != 3 or
            q.rgb.shape[0] != 3 or q.rgb.numel() == 0):
        raise ValueError('expected nonempty FP32 RGB in CHW order')
    if torch.get_num_threads() != 1 or torch.is_autocast_enabled(q.rgb.device.type):
        raise ValueError('expected one host thread and autocast disabled')

    y = _zero_mean(q.y).contiguous()
    peak = float(y.abs().amax())
    if not isfinite(peak):
        raise ValueError('nonfinite luminance')
    maps = {name: torch.zeros_like(y) for name in names}
    if peak == 0:
        return maps

    best = maps['AxisWeight'] if 'AxisWeight' in maps else torch.zeros_like(y)
    outputs = [(maps[name], _SOURCE[name]) for name in names if name != 'AxisWeight']
    requested = ('HarmonicWeight', *(source for _, source in outputs))
    spectrum = torch.fft.fft2(mirror_pad(y, 32, 32, 32, 32), norm='ortho')
    fx, fy, taper, radial = _log_bank(*spectrum.shape, y)
    radial = radial[:2]
    del taper
    for angle in _ANGLES:
        z4, z8 = local._responses(spectrum, fx, fy, radial, angle)
        # All ring samples use this direction, even if neighbours prefer another.
        fields = local._readouts(z4, z8, requested)
        weight = fields['HarmonicWeight']
        if outputs:
            # A zero weight yields zero for every readout. Strict > keeps the
            # first maximum in the original 0, 30, ..., 150 degree order.
            take = weight > best
            for dest, source in outputs:
                torch.where(take, fields[source], dest, out=dest)
            del take
        torch.maximum(best, weight, out=best)
        del z4, z8, weight, fields
    return maps
