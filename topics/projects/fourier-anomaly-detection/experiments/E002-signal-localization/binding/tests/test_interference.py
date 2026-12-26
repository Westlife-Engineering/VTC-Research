"""Synthetic CPU oracles for the relative-phase intervention and its RMS controls."""
from fractions import Fraction
import json

import numpy as np
import pytest
import torch

from binding import interference as it
from explore import placement
from signalops.spectral import EPS, Spectral


def image(shape=(77, 113)):
    return Spectral(torch.rand((3, *shape), generator=torch.Generator().manual_seed(173)))


def test_specs_and_inputs():
    json.dumps(it.SPECS, allow_nan=False)
    assert len(it.SPECS) == 11
    assert list(it.SPECS) == [m for group in it.PACKETS for m in group]
    assert not any(name.startswith('Q') for name in it.SPECS)
    for m, spec in it.SPECS.items():
        assert spec['k'] == 0 and m not in spec['controls']
        assert set(spec['controls']) <= it.SPECS.keys() | {'Q11', 'Q06', 'Q02'}
    for m in it.CONTROLS:
        assert it.SPECS[m]['setup'] == placement.SPECS[m]['setup']
    assert not set(it.FUSIONS).intersection(placement.SPECS['FPhaseChromaSum']['controls'])
    q = image()
    for names in ([], ['IFlip', 'IFlip'], ['Q11']):
        with pytest.raises(ValueError):
            it.compute(names, q)
    with pytest.raises(ValueError):
        it.compute(['IFlip'], Spectral(q.rgb.double()))


@pytest.mark.parametrize('shape', [(1, 1), (1, 79), (75, 1), (2, 3), (17, 18), (36, 36), (77, 113)])
def test_individual_and_packet_equality_and_exact_original_controls(shape):
    q = image(shape)
    all_maps, diag = it.compute(list(it.SPECS), q)
    json.dumps(diag, allow_nan=False)
    replay, _ = placement.compute(list(it.CONTROLS), Spectral(q.rgb.clone()))
    assert all(torch.equal(replay[m], all_maps[m]) for m in replay)
    original = q.maps({'Q11'})['Q11']
    split, _ = it._split(q, {'Q11'}, False)
    assert torch.equal(original, split['Q11'])
    for packet in it.PACKETS:
        group = list(packet)[::-1]
        maps, info = it.compute(group, Spectral(q.rgb.clone()))
        assert list(maps) == group
        assert info == ({} if packet == it.CONTROLS else diag)
        for m, v in maps.items():
            single, stats = it.compute([m], Spectral(q.rgb.clone()), diagnostics=False)
            assert not stats and torch.equal(single[m], v) and torch.equal(all_maps[m], v)
            assert v.shape == shape and v.dtype == torch.float32 and v.is_contiguous()
            assert torch.isfinite(v).all() and v.min() >= 0


@pytest.mark.parametrize('shape', [(1, 1), (15, 17), (44, 108)])
def test_constant_zero_and_eps(shape):
    flat = torch.tensor([.3, .8, .1])[:, None, None].expand(3, *shape).clone()
    maps, diag = it.compute(list(it.SPECS), Spectral(flat))
    assert all(not v.any() for v in maps.values())
    assert all(x == 0 for x in diag.values())
    q = image(shape)
    # Neither a coefficient at EPS nor a weaker one should survive Q11's strict threshold.
    q.__dict__['_spectrum'] = torch.zeros_like(q._spectrum)
    q._spectrum[0, 1], q._spectrum[0, -2] = EPS, EPS/2
    maps, diag = it.compute(list(it.SINGLES), q)
    assert all(not v.any() for v in maps.values())
    assert all(x == 0 for x in diag.values())


@pytest.mark.parametrize('h,w', [(65, 67), (100, 100), (80, 108)])
def test_exact_radial_split(h, w):
    expected = [[Fraction(min(i, h-i), h)**2 + Fraction(j, w)**2 < Fraction(1, 16)
                 for j in range(w//2+1)] for i in range(h)]
    mask = it._low_mask(h, w, torch.device('cpu'))
    assert torch.equal(mask, torch.tensor(expected))
    assert mask[0, 0] and not mask[0, -1]
    if h == w == 100:
        assert not mask[0, 25] and not mask[15, 20] and not mask[-7, 24]
        assert mask[0, 24] and mask[14, 20]


def smooth(x):
    """Independent separable Gaussian, radius 6, reflected without repeating endpoints."""
    kernel = np.exp(-np.arange(-6, 7, dtype=np.float64)**2/8)
    kernel /= kernel.sum()
    for axis in [1, 0]:
        x = np.apply_along_axis(lambda a: np.convolve(np.pad(a, 6, mode='reflect'), kernel,
                                                       mode='valid'), axis, x)
    return x


@pytest.mark.parametrize('shape', [(77, 113), (92, 108)])
def test_full_double_dft_energy_operators_and_signed_cross_term(shape):
    q = image(shape)
    x = q.y.double().numpy()
    raw = np.pad(x - x.mean(), 32, mode='reflect')
    z = np.fft.fft2(raw, norm='ortho')
    phase = z/np.maximum(abs(z), EPS) * (abs(z) > EPS)
    y, x = [np.fft.fftfreq(n) for n in raw.shape]
    low = np.hypot(y[:, None], x) < .25
    u, v = [np.fft.ifft2(phase * mask, norm='ortho').real[32:-32, 32:-32]
            for mask in [low, ~low]]
    expected = dict(Q11=smooth((u+v)**2), IIncoherent=smooth(u**2 + v**2),
                    IFlip=smooth((u-v)**2), ILow=smooth(u**2), IHigh=smooth(v**2))
    cross = smooth(2*u*v)
    assert cross.min() < 0 < cross.max()
    maps, diag = it.compute(list(it.SINGLES), q)
    maps.update(q.maps({'Q11'}))
    for m, want in expected.items():
        np.testing.assert_allclose(maps[m], want, atol=2e-5, rtol=1e-4)
    np.testing.assert_allclose((maps['Q11'] - maps['IFlip'])/2, cross, atol=2e-5, rtol=1e-4)
    assert 0 < diag['i_cross_ratio'] <= 1
    assert abs(diag['i_cross_mean']) < diag['i_cross_abs_mean']
    assert all(diag[k] < 3e-6 for k in ('i_midpoint_max_abs', 'i_bands_max_abs', 'i_cross_max_abs'))


def test_flipping_high_phase_reverses_signed_interference_at_fixed_amplitude():
    # Padded 100 x 100. Two carriers straddle the cut, with the latter exactly at 1/4.
    q = image((36, 36))
    q.__dict__['_spectrum'] = torch.zeros_like(q._spectrum)
    q._spectrum[0, 22], q._spectrum[0, 25] = 3, 2
    results = []
    for sign in (1, -1):
        q._spectrum[0, 25] = sign*2
        out, _ = it.compute(list(it.SINGLES), q)
        out.update(q.maps({'Q11'}))
        results.append(out)
    a, b = results
    diff = a['Q11'] - a['IIncoherent']
    assert diff.min() < -1e-4 and diff.max() > 1e-4
    for name in ('ILow', 'IHigh', 'IIncoherent'):
        torch.testing.assert_close(a[name], b[name], atol=1e-9, rtol=2e-6)
    torch.testing.assert_close(a['Q11'], b['IFlip'], atol=1e-9, rtol=2e-6)
    torch.testing.assert_close(b['Q11'], a['IFlip'], atol=1e-9, rtol=2e-6)
    for keep in (22, 25):
        q._spectrum.zero_()
        q._spectrum[0, keep] = 1
        out, _ = it.compute(list(it.SINGLES), q)
        assert not out['IHigh' if keep == 22 else 'ILow'].any()
        assert torch.equal(out['IIncoherent'], out['IFlip'])


def test_fusion_rms_and_fixed_midpoint_identity():
    q = image()
    maps, _ = it.compute(list(it.SPECS), q)
    maps.update(q.maps({'Q11', 'Q06'}))
    def rms(name):
        return maps[name].double().square().mean().sqrt().clamp_min(EPS)
    for name, (source, mode) in it.FUSIONS.items():
        divisor = rms(source if mode == 'Sum' else 'Q11')
        want = (maps[source].double()/divisor + maps['Q06'].double()/rms('Q06'))/2
        torch.testing.assert_close(maps[name].double(), want, atol=5e-7, rtol=1e-6)
    mid = (maps['FPhaseChromaSum'] + maps['IFlipChromaFixed'])/2
    torch.testing.assert_close(mid, maps['IIncoherentChromaFixed'], atol=1e-6, rtol=1e-6)
    assert not torch.equal(maps['IIncoherentChromaSum'], maps['IIncoherentChromaFixed'])
    assert not torch.equal(maps['IFlipChromaSum'], maps['IFlipChromaFixed'])


def test_single_query_dependencies(monkeypatch):
    q = image()
    calls = []
    restore = q._restore
    def record(phase):
        calls.append('inverse')
        return restore(phase)
    def unused(*args, **kwargs):
        raise AssertionError('unrequested dependency')
    monkeypatch.setattr(q, '_restore', record)
    monkeypatch.setattr(q, 'maps', unused)
    for m, n in [('ILow', 1), ('IHigh', 2), ('IFlip', 2), ('IIncoherent', 2)]:
        calls.clear()
        it.compute([m], q, diagnostics=False)
        assert len(calls) == n
    monkeypatch.setattr(it, '_low_mask', unused)
    it.compute(list(it.CONTROLS), image(), diagnostics=False)
