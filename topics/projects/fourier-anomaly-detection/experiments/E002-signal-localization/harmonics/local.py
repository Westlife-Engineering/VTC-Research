"""Single-image phase mismatch in a fixed 8..16 Chebyshev ring. See LOCAL.md."""
from __future__ import annotations

from math import isfinite, pi

import torch
import torch.nn.functional as F

from expansion.modes import _ANGLES, _LG, _WAVES, _axis, _log_bank
from signalops.spectral import EPS, Spectral, _zero_mean, mirror_pad

READOUTS = ('Harmonic', 'HarmonicOne', 'HarmonicThree', 'HarmonicWeight',
            'HarmonicCoherent', 'HarmonicShift')
_ORDER = dict(zip(READOUTS, [2, 1, 3, None, 2, 2]))
assert _WAVES[:2] == (4, 8) and _ANGLES == (0, 30, 60, 90, 120, 150)
SPECS = {
    name: dict(k=0, controls=list(READOUTS[1:]) if name == 'Harmonic' else [],
               setup=dict(version='harmonic_local_v1', readout=name, input='Y - mean(Y)',
                          dtype='float32/complex64', fft='ortho', pad=32, boundary='reflect',
                          filter='E002 analytic log-Gabor', angles_deg=list(_ANGLES),
                          wavelengths=[4, 8], sigma_on_f=_LG['sigma_on_f'],
                          sigma_theta_deg=_LG['sigma_theta_deg'], taper=_LG['cosine_taper'],
                          kernel_rms_floor=EPS, weight='min(A4,A8) if both > eps, else 0',
                          amplitude_eps=EPS,ring_floor=EPS,order=_ORDER[name],
                          shift='roll(+H//2,+W//2) on U4 only' if name == 'HarmonicShift' else None,
                          zero_phase_unit=1, ring='8 <= Chebyshev distance <= 16',
                          empty_ring=0, combine='max over six directions'))
    for name in READOUTS
}


def _responses(spectrum, fx, fy, radial, angle):
    """E002 expansion.modes._oriented_pc gains, retaining complex z4 and z8."""
    c, s = _axis(angle)
    dot = c*fx + s*fy
    delta = torch.atan2((c*fy - s*fx).abs_(), dot.abs())
    sigma = _LG['sigma_theta_deg']*pi/180
    angular = delta.square_().mul_(-0.5/sigma**2).exp_().mul_(dot.sign_().add_(1))
    fields = []
    for band in radial:
        gain = angular * band
        gain.div_(gain.square().mean().sqrt().clamp_min(EPS))
        z = torch.fft.ifft2(spectrum*gain, norm='ortho')
        fields.append(z[32:-32, 32:-32].contiguous())
    return fields


def _ring(x):
    """Sum channels over four disjoint strips, avoiding outer-minus-guard cancellation."""
    h, w = x.shape[-2:]
    a = mirror_pad(x, 16, 16, 16, 16)

    def pool(v, kernel):
        return F.avg_pool2d(v, kernel, stride=1, divisor_override=1)

    # Full width top and bottom strips, then the 15-row middle at left and right.
    vertical = pool(pool(a, (1, 33)), (9, 1))
    horizontal = pool(pool(a[..., 9:-9, :], (15, 1)), (1, 9))
    return ((vertical[..., :h, :] + vertical[..., 24:, :]) +
            (horizontal[..., :w] + horizontal[..., 24:]))


def _unit(z, amplitude):
    # A suppressed coefficient has no phase. Use angle zero, even when that phase
    # is later shifted onto another pixel. Neither operation changes weights.
    valid = amplitude > EPS
    den = amplitude.clamp_min(EPS)
    return torch.complex(torch.where(valid, z.real/den, 1.),torch.where(valid,z.imag/den,0.))


def _readouts(z4, z8, names, zero_counts=None):
    """Apply each readout independently to one aligned pair of complex fields."""
    a4, a8 = z4.abs(), z8.abs()
    weight = torch.minimum(a4, a8)
    weight.masked_fill_(weight<=EPS,0.)
    result = {}
    if 'HarmonicWeight' in names:
        result['HarmonicWeight'] = weight
    if len(result) == len(names) and zero_counts is None:
        return result
    u4, u8 = _unit(z4, a4), _unit(z8, a8)
    ring_weight = _ring(weight.unsqueeze(0))[0]
    den = ring_weight.clamp_min(EPS)
    if zero_counts is not None:
        zero_counts.append(torch.stack(((a4 == 0).sum(),(a8 == 0).sum(),(a4<=EPS).sum(),
            (a8<=EPS).sum(),(weight==0).sum(),(ring_weight<=EPS).sum())))
    for name in ('Harmonic', 'HarmonicOne', 'HarmonicThree', 'HarmonicShift'):
        coherent = name == 'Harmonic' and 'HarmonicCoherent' in names
        if name not in names and not coherent:
            continue
        fine = u4
        if name == 'HarmonicShift':
            h, w = weight.shape
            fine = torch.roll(u4, shifts=(h//2, w//2), dims=(0, 1))
        p = _ORDER[name]
        coarse = u8 if p == 1 else u8*u8
        if p == 3:
            coarse = coarse*u8
        beta = coarse*fine.conj()
        re, im = _ring(torch.stack((weight*beta.real, weight*beta.imag))) / den
        length = torch.hypot(re, im)
        if coherent:
            result['HarmonicCoherent'] = weight*length
        if name in names:
            aligned = beta.real*re + beta.imag*im
            result[name] = weight*(length-aligned).clamp_min_(0)
    return result


@torch.no_grad()
def compute(names, q: Spectral, *, audit=True):
    """Return ordered nonnegative HW FP32 maps and optional JSON-safe diagnostics."""
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError('expected distinct harmonic readouts')
    if q.rgb.dtype != torch.float32 or q.rgb.ndim != 3 or q.rgb.shape[0] != 3:
        raise ValueError('expected FP32 RGB in CHW order')
    if torch.get_num_threads() != 1 or torch.is_autocast_enabled(q.rgb.device.type):
        raise ValueError('expected one host thread and autocast disabled')
    y = _zero_mean(q.y).contiguous()
    peak = float(y.abs().amax())
    if not isfinite(peak):
        raise ValueError('nonfinite luminance')
    maps = {name: torch.zeros_like(y) for name in names}
    zero_counts = [] if audit else None
    if peak > 0:
        spectrum = torch.fft.fft2(mirror_pad(y, 32, 32, 32, 32), norm='ortho')
        fx, fy, _, radial = _log_bank(*spectrum.shape, y)
        for angle in _ANGLES:
            z4, z8 = _responses(spectrum, fx, fy, radial[:2], angle)
            fields = _readouts(z4, z8, names, zero_counts)
            for name in names:
                torch.maximum(maps[name], fields[name], out=maps[name])
            del fields, z4, z8
    diag = {}
    if audit:
        diag.update(harmonic_constant=int(peak == 0), harmonic_directions=len(_ANGLES))
        n = len(_ANGLES)*y.numel()
        z4,z8,w4,w8,inactive,empty = torch.stack(zero_counts).sum(0).tolist() if zero_counts else (n,)*6
        diag.update(harmonic_samples=n, harmonic_zero4_fraction=z4/n, harmonic_zero8_fraction=z8/n)
        diag.update(harmonic_weak4_fraction=w4/n,harmonic_weak8_fraction=w8/n,
                    harmonic_inactive_fraction=inactive/n,harmonic_empty_ring_fraction=empty/n)
        interior = y[16:-16,16:-16].numel()
        diag['harmonic_border_area'] = 1-interior/y.numel()
        for name, response in maps.items():
            mean, maximum, inner = torch.stack([response.mean(),response.amax(),
                                                 response[16:-16,16:-16].sum()/y.numel()]).tolist()
            diag[name+'_mean'] = mean
            diag[name+'_max'] = maximum
            diag[name+'_border_mass'] = max(0.,1-inner/mean) if mean>0 else 0.
    return maps, diag
