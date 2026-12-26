"""Q11 angular interventions with fixed power in every nonempty radial ring."""
from __future__ import annotations

from functools import lru_cache
from math import pi
from typing import NamedTuple

import numpy as np
import torch

from signalops.spectral import EPS, Spectral, _zero_mean, mirror_pad


_PAD = 32
_GAIN = 0.5
_SETUP = dict(
    base="Q11", precision="FP32", mirror_px=_PAD, spectrum="ortho rfft2",
    support="original A > eps for both estimators", eps=EPS, smooth_energy_sigma=2,
    rings="j/32 <= radius < (j+1)/32 cycles/px, j=1..15, other gains 1",
    moment="two-sided power-weighted mean of (cos2theta,sin2theta) minus support mean",
    profile="dot(u - support_mean, moment) / max(1, peak absolute dot within ring)",
    power_gain=_GAIN, empty="unit gain", tapered_estimator="cosine on extension only",
    audit_min_pairs=4, audit_weak_rms=10*EPS,
)


def _spec(sign, taper, *controls):
    return dict(k=0, controls=list(controls), setup=dict(**_SETUP, sign=sign, taper=taper))


SPECS = {
    "APlus": _spec(1, False, "Q11", "AMinus"),
    "AMinus": _spec(-1, False, "Q11"),
    "ATaperPlus": _spec(1, True, "Q11", "ATaperMinus", "APlus"),
    "ATaperMinus": _spec(-1, True, "Q11", "AMinus"),
}


class _Layout(NamedTuple):
    lengths: tuple[int, ...]
    index: torch.Tensor
    reverse: torch.Tensor
    ring: torch.Tensor
    ux: torch.Tensor
    uy: torch.Tensor
    weight: torch.Tensor

    def pack(self, x):
        return x.reshape(-1).index_select(0, self.index)

    def expand(self, by_ring):
        return by_ring.index_select(-1, self.ring)

    def sums(self, x):
        # Contiguous, fixed segments. No unordered accumulation into repeated indices.
        return torch.stack([v.sum(dim=-1) for v in x.split(self.lengths, dim=-1)], dim=-1)

    def moments(self, weights):
        return self.sums(torch.stack((weights, weights*self.ux, weights*self.uy)))


@lru_cache(maxsize=2)
def _layout(h: int, w: int, device: torch.device) -> _Layout:
    """One static, image-independent permutation per padded geometry and device."""
    # Compare squared radii as exact integers on the common denominator (H W)^2.
    # In particular, neither Nyquist line belongs to the 15 intervened rings.
    y = np.arange(h, dtype=np.int64)
    y = np.where(2*y < h, y, y-h) * w
    x = np.arange(w//2 + 1, dtype=np.int64) * h
    edges = (np.arange(1, 17, dtype=np.int64) * (h*w))**2
    labels = np.searchsorted(edges, (y[:, None]**2 + x**2)*1024, side="right")
    labels = labels.ravel().astype(np.uint8)
    counts = np.bincount(labels, minlength=17)
    order = np.argsort(labels, kind="stable")
    index = order[counts[0]:len(labels)-counts[16]].astype(np.int32)
    # Entry zero in the gain table is reserved for untouched frequencies.
    reverse = np.zeros(labels.size, dtype=np.int32)
    reverse[index] = np.arange(1, len(index)+1, dtype=np.int32)
    ring = labels[index].astype(np.int32) - 1
    fx = x[index % len(x)].astype(np.float32)
    fy = y[index // len(x)].astype(np.float32)
    radius2 = fx*fx + fy*fy
    ux, uy = (fx*fx - fy*fy)/radius2, (2*fx*fy)/radius2
    weight = np.where(fx == 0, 1, 2).astype(np.float32)
    return _Layout(tuple(map(int, counts[1:16])), *(
        torch.as_tensor(a, device=device) for a in (index, reverse, ring, ux, uy, weight)
    ))


def _nonzero(x):
    return torch.where(x > 0, x, 1.0)


def _tapered_input(query):
    padded = mirror_pad(_zero_mean(query.y), _PAD, _PAD, _PAD, _PAD)
    distance = torch.arange(1, _PAD+1, dtype=padded.dtype, device=padded.device)
    edge = 0.5 * (1 + torch.cos(distance * (pi/_PAD)))
    # Operate only on the reflected strip. A corner receives the product of both axes.
    padded[:, :_PAD].mul_(edge.flip(0))
    padded[:, -_PAD:].mul_(edge)
    padded[:_PAD].mul_(edge.flip(0)[:, None])
    padded[-_PAD:].mul_(edge[:, None])
    return padded


def _base(query):
    amplitude = query._spectrum.abs()
    phase = query._spectrum / amplitude.clamp_min(EPS)
    phase = phase.masked_fill(amplitude <= EPS, 0)
    layout = _layout(*query._fft_shape, amplitude.device)
    original = layout.pack(amplitude)
    weights = layout.weight * (original > EPS)
    counts, ux, uy = layout.moments(weights)
    center = torch.stack((ux, uy)) / _nonzero(counts)
    return phase, layout, original, weights, counts, center


def _profile(layout, weights, center, amplitude):
    p = amplitude.square()
    energy, sx, sy = layout.moments(weights*p)
    moment = torch.stack((sx, sy)) / _nonzero(energy) - center
    moment = moment.masked_fill(energy == 0, 0)
    bias = (moment * center).sum(0)
    mx, my, dot = layout.expand(torch.cat((moment, bias[None])))
    raw = (mx*layout.ux + my*layout.uy - dot).masked_fill_(weights == 0, 0)
    peak = torch.stack([v.abs().amax() for v in raw.split(layout.lengths)])
    profile = raw / layout.expand(peak.clamp_min(1))
    return profile, moment, energy


def _steer(phase, layout, profile, sign):
    power = 1 + (sign*_GAIN) * profile
    gains = torch.cat((power.new_ones(1), power.sqrt())).index_select(0, layout.reverse)
    return phase * gains.view_as(phase)


def _ring_power(layout, spectrum):
    # Measure the actual complex coefficients, including FP32 normalization error.
    z = layout.pack(spectrum)
    return layout.sums(layout.weight * (z.real.square() + z.imag.square()))


def _profile_audit(diag, label, layout, weights, counts, amplitude, profile, moment, energy):
    n = counts.sum().clamp_min(1)
    active = counts > 0
    rms = (energy / _nonzero(counts)).sqrt()
    # Participation ratio on independent conjugate pairs. Each full-spectrum pair
    # contributes twice to both sums. Diagnostics never mask or rescale a response.
    fourth = layout.sums(weights * amplitude.square().square())
    pairs = energy.square() / _nonzero(2*fourth)
    errors = layout.sums(weights * profile).abs() / _nonzero(counts)
    diag.update({
        f"a_{label}_weak_rings": (active & (rms <= _SETUP["audit_weak_rms"])).sum(),
        f"a_{label}_fragile_rings": (active & (pairs < _SETUP["audit_min_pairs"])).sum(),
        f"a_{label}_zero_power_rings": (active & (energy == 0)).sum(),
        f"a_{label}_mx": moment[0].mean(),
        f"a_{label}_my": moment[1].mean(),
        f"a_{label}_m_rms": ((counts * moment.square().sum(0)).sum() / n).sqrt(),
        f"a_{label}_h_rms": ((weights * profile.square()).sum() / n).sqrt(),
        f"a_{label}_max_center_error": errors.max(),
    })


def _shift_audit(diag, counts, weights, plain, taper):
    h0, m0 = plain
    h1, m1 = taper
    n = counts.sum().clamp_min(1)
    axis_weight = (counts * m0.norm(dim=0) * m1.norm(dim=0)).sum()
    diag.update(
        a_delta_m_rms=((counts * (m1-m0).square().sum(0)).sum() / n).sqrt(),
        a_delta_h_rms=((weights * (h1-h0).square()).sum() / n).sqrt(),
        a_axis_weight=axis_weight / n,
        a_axis_cos2=(counts * (m0*m1).sum(0)).sum() / _nonzero(axis_weight),
    )


def _scalars(diag):
    result = {}
    for dtype in (torch.int64, torch.float32):
        keys = [k for k, v in diag.items() if v.dtype == dtype]
        if keys:
            result.update(zip(keys, torch.stack([diag[k] for k in keys]).tolist()))
    assert len(result) == len(diag)
    return result


@torch.no_grad()
def compute(names: list[str], query: Spectral, *, diagnostics=True):
    """Only the direction estimate ever sees the tapered extension."""
    if not names or len(set(names)) != len(names) or not set(names) <= SPECS.keys():
        raise ValueError(f"Expected distinct angular method names, got {names!r}")
    phase, layout, original, weights, counts, center = _base(query)
    maps, diag, estimates = {}, {}, {}
    if diagnostics:
        baseline = _ring_power(layout, phase)
        diag.update(a_active_bins=counts.sum().long(), a_empty_rings=(counts == 0).sum(),
                    a_sparse_rings=((counts > 0) & (counts < 2*_SETUP["audit_min_pairs"])).sum())
        for j, value in enumerate(counts.long(), 1):
            diag[f"a_r{j:02d}_bins"] = value
    for taper, label in ((False, "plain"), (True, "taper")):
        group = [m for m in names if SPECS[m]["setup"]["taper"] == taper]
        if not group:
            continue
        if taper:
            amplitude = layout.pack(torch.fft.rfft2(_tapered_input(query), norm="ortho")).abs()
        else:
            amplitude = original
        profile, moment, energy = _profile(layout, weights, center, amplitude)
        if diagnostics:
            estimates[label] = profile, moment
            _profile_audit(diag, label, layout, weights, counts, amplitude, profile, moment, energy)
        for name in group:
            coefficients = _steer(phase, layout, profile, SPECS[name]["setup"]["sign"])
            maps[name] = query.gauss(query._restore(coefficients).square(), 2)
            if diagnostics:
                relative = (_ring_power(layout, coefficients)-baseline).abs() / _nonzero(baseline)
                diag[f"a_{name}_max_power_rel"] = relative.max()
                for j, value in enumerate(relative, 1):
                    diag[f"a_{name}_r{j:02d}_power_rel"] = value
            del coefficients
    if len(estimates) == 2:
        _shift_audit(diag, counts, weights, estimates["plain"], estimates["taper"])
    return {name: maps[name] for name in names}, _scalars(diag)
