"""Synthetic CPU tests for harmonic readouts, without labels, data or GPU workers."""
import json

import numpy as np
import pytest
from scipy.ndimage import correlate
import torch

from harmonics import local as op
from signalops.spectral import Spectral


NAMES = ('Harmonic', 'HarmonicOne', 'HarmonicThree', 'HarmonicWeight',
         'HarmonicCoherent', 'HarmonicShift')


def query(h, w):
    return Spectral(torch.rand(3, h, w, generator=torch.Generator().manual_seed(42)))


def ring_mask():
    y, x = np.ogrid[-16:17, -16:17]
    return (np.maximum(abs(x), abs(y)) >= 8).astype(float)


def test_ring_alignment_and_zero_support():
    x = torch.zeros(2, 47, 45)
    x[0, 23, 22] = 1.e8
    x[0, 23, 30] = 1.
    x[1] = 1.
    totals = op._ring(x)
    assert totals[0, 23, 22] == 1.
    assert torch.all(totals[1] == 864)
    # A single large centre has no supported ring and no incoherence score.
    z = torch.zeros(47, 45, dtype=torch.complex64)
    z[23, 22] = 1.e8+0j
    fields = op._readouts(z, z, NAMES)
    for name in NAMES:
        if name != 'HarmonicWeight':
            assert torch.count_nonzero(fields[name]) == 0


def test_ideal_translation_and_local_change():
    # Perfect analytic bands. This identity need not hold after broad LogGabor filters.
    theta = torch.arange(67, dtype=torch.float32)[None, :].repeat(49, 1)*(torch.pi/4)
    z8 = torch.polar(torch.ones_like(theta), theta)
    z4 = torch.polar(2*torch.ones_like(theta), 2*theta)
    initial = op._readouts(z4, z8, NAMES)
    assert initial['Harmonic'].amax() < 1.e-6
    assert torch.allclose(initial['HarmonicCoherent'], torch.ones_like(theta), atol=1.e-6, rtol=0)
    # Global translation rotates the two bands by delta and twice delta.
    rot = torch.polar(torch.tensor(1.), torch.tensor(.37))
    moved = op._readouts(z4*rot*rot, z8*rot, NAMES)
    for name in NAMES:
        torch.testing.assert_close(moved[name], initial[name], atol=2.e-6, rtol=0)
    y, x = 24, 32
    # Shifting both ideal waves locally by 4 px negates z8 but leaves z4 unchanged.
    z8[y, x] *= -1
    shifted = op._readouts(z4, z8, NAMES)
    assert shifted['Harmonic'][y, x] < 1.e-6
    for name in ('HarmonicOne', 'HarmonicThree'):
        assert shifted[name][y, x] > .1
    # A relative phase jump of pi now breaks the 2:1 correspondence at that point.
    z4[y, x] *= -1
    broken = op._readouts(z4, z8, NAMES)
    assert broken['Harmonic'][y, x].item() == pytest.approx(2., abs=1.e-6)
    assert broken['HarmonicShift'][y, x] == shifted['HarmonicShift'][y, x]
    assert torch.equal(broken['HarmonicWeight'], initial['HarmonicWeight'])
    assert broken['HarmonicCoherent'][y, x] == initial['HarmonicCoherent'][y, x]


def oracle_fields(z4, z8):
    """Independent double precision phase angles and direct square-ring convolution."""
    w = np.minimum(abs(z4), abs(z8))
    w[w<=1.e-6]=0.
    den = correlate(w, ring_mask(), mode='mirror')
    out = {'HarmonicWeight': w}
    for name, p in [('Harmonic', 2), ('HarmonicOne', 1), ('HarmonicThree', 3), ('HarmonicShift', 2)]:
        phi = np.where(abs(z4) > 1.e-6, np.angle(z4), 0.)
        if name == 'HarmonicShift':
            phi = np.roll(phi, (phi.shape[0]//2, phi.shape[1]//2), axis=(0, 1))
        beta = p*np.where(abs(z8)>1.e-6,np.angle(z8),0.)-phi
        value = w*np.exp(1j*beta)
        mean = (correlate(value.real, ring_mask(), mode='mirror') +
                1j*correlate(value.imag, ring_mask(), mode='mirror')) / np.maximum(den,1.e-6)
        out[name] = w*abs(mean)*(1-np.cos(beta-np.angle(mean)))
        if name == 'Harmonic':
            out['HarmonicCoherent'] = w*abs(mean)
    return out


def test_shift_moves_phase_only_even_when_donor_is_zero():
    rng = np.random.default_rng(70)
    z4, z8 = (rng.normal(size=(2, 17, 21))+1j*rng.normal(size=(2, 17, 21))).astype('complex64')
    z4[::3, ::3] = 0
    z8[::5, 1::5] = 0
    z4[1::7,1::7] = -5e-7j
    fields = op._readouts(torch.from_numpy(z4), torch.from_numpy(z8), NAMES)
    expected = oracle_fields(z4.astype(complex), z8.astype(complex))
    for name in NAMES:
        np.testing.assert_allclose(fields[name], expected[name], rtol=2.e-5, atol=5.e-7)
    assert torch.all(fields['HarmonicShift'][::3, ::3] == 0)


def full_oracle(rgb):
    """NumPy double full-spectrum formula with two bands and explicit six-axis quadrature."""
    y = np.einsum('ijk,i->jk', rgb.astype(float), [.299, .587, .114])
    fft = np.fft.fft2(np.pad(y-y.mean(), 32, mode='reflect'), norm='ortho')
    fx, fy = np.meshgrid(np.fft.fftfreq(fft.shape[1]), np.fft.fftfreq(fft.shape[0]))
    r = np.hypot(fx, fy)
    rise = np.clip((r-1/64)*64, 0, 1)
    fall = np.clip((.5-r)*10, 0, 1)
    taper = np.sin(np.pi*rise/2)**2 * np.sin(np.pi*fall/2)**2
    out = {m: np.zeros_like(y) for m in NAMES}
    for degrees in range(0, 180, 30):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle) if degrees != 90 else 0., np.sin(angle)
        along, cross = c*fx+s*fy, c*fy-s*fx
        delta = np.arctan2(abs(cross), abs(along))
        oriented = (1+np.sign(along))*np.exp(-.5*(delta/np.deg2rad(20))**2)
        fields = []
        for wavelength in [4, 8]:
            radial = np.log(np.maximum(r, 1.e-6)*wavelength)/np.log(.55)
            gain = oriented*taper*np.exp(-.5*radial**2)
            gain /= np.sqrt(np.mean(gain**2))
            fields.append(np.fft.ifft2(fft*gain, norm='ortho')[32:-32, 32:-32])
        for name, value in oracle_fields(*fields).items():
            out[name] = np.maximum(out[name], value)
    return out


def test_full_rgb_odd_size_independent_oracle():
    q = query(35, 39)
    maps, _ = op.compute(NAMES, q)
    reference = full_oracle(q.rgb.numpy())
    for name in NAMES:
        np.testing.assert_allclose(maps[name], reference[name], rtol=5.e-5, atol=5.e-6, err_msg=name)


@pytest.mark.parametrize('shape', [(47, 82), (77, 53), (15, 11), (37, 1)])
def test_unshared_readouts_match_reordered_packets(shape):
    q = query(*shape)
    maps, diag = op.compute(NAMES[::-1], q)
    assert tuple(maps) == NAMES[::-1]
    json.dumps(diag, allow_nan=False)
    assert diag['harmonic_samples'] == 6*np.prod(shape)
    for name in NAMES:
        one, empty = op.compute([name], Spectral(q.rgb.clone()), audit=False)
        assert empty == {} and torch.equal(one[name], maps[name])
        assert one[name].dtype == torch.float32 and one[name].is_contiguous()
        assert torch.isfinite(one[name]).all() and one[name].min() >= 0
    for part in (NAMES[:3], NAMES[3:]):
        packed, info = op.compute(part, q)
        for name in part:
            assert torch.equal(packed[name], maps[name]) and info[name+'_mean'] == diag[name+'_mean']


@pytest.mark.parametrize('value', [0., .22, 1.])
def test_constant_input(value):
    maps, info = op.compute(NAMES, Spectral(torch.full((3, 13, 15), value)))
    assert info['harmonic_zero4_fraction'] == info['harmonic_zero8_fraction'] == 1
    assert info['harmonic_constant'] == 1
    assert all(torch.count_nonzero(v) == 0 for v in maps.values())


def test_specs_and_rejections():
    assert tuple(op.SPECS) == NAMES and op.SPECS[NAMES[0]]['controls'] == list(NAMES[1:])
    assert all(spec['k'] == 0 for spec in op.SPECS.values())
    json.dumps(op.SPECS, allow_nan=False)
    for invalid in ([], ['bad'], ['Harmonic', 'Harmonic']):
        with pytest.raises(ValueError):
            op.compute(invalid, query(3, 5))
    with pytest.raises(ValueError):
        op.compute(NAMES, Spectral(torch.zeros(3, 12, 12, dtype=torch.float64)))
    with pytest.raises(ValueError):
        op.compute(NAMES, Spectral(torch.full((3, 12, 12), float('nan'))))


def test_single_carrier_leaks_into_both_bands():
    # An exactly on-bin sinusoid with no second harmonic. Work on the padded FFT
    # lattice itself to exclude real-image extension and finite-support seams.
    theta = torch.arange(128, dtype=torch.float32)*(torch.pi/4)
    y = theta.cos()[None, :].repeat(128, 1)
    fft = torch.fft.fft2(y, norm='ortho')
    fx, fy, _, radial = op._log_bank(*fft.shape, y)
    z4, z8 = op._responses(fft, fx, fy, radial[:2], 0)
    assert z4.dtype == z8.dtype == torch.complex64
    # Both responses carry the SAME phase ramp despite distinct nominal centres.
    assert z4.abs().min() > .1 and z8.abs().min() > .1
    torch.testing.assert_close(z4/z4.abs(), z8/z8.abs(), atol=2.e-5, rtol=0)
