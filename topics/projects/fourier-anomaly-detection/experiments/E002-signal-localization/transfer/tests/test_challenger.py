"""CPU-only synthetic checks of transfer A2 against E002 and direct NumPy sums."""
import numpy as np
import pytest
import torch

from signalops.spectral import Spectral, gauss
from transfer import challenger


NAMES = ('RingPhase', 'RingShift', 'BoxPhase', 'RingLap', 'LapEnergy', 'RingChroma')


def _rgb(h, w):
    return torch.rand((3, h, w), generator=torch.Generator().manual_seed(319))


def _background(x, box=False):
    # Direct 2D FP64 sum of the included pixels. Do not use a difference of
    # box sums, the implementation's strip decomposition or its padding code.
    y, z = np.ogrid[-16:17, -16:17]
    included = np.maximum(np.abs(y), np.abs(z)) >= (0 if box else 8)
    assert int(included.sum()) == (1089 if box else 864)
    padded = np.pad(x, 16, mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (33, 33))
    return np.einsum('ijkl,kl->ij', windows, included, dtype=np.float64)/included.sum()


def _reference(x, *, box=False, shift=False):
    x = x.numpy().astype(np.float64)
    background = _background(x, box)
    if shift:
        h, w = x.shape
        # Read the donor at a negative offset. Odd dimensions make a reversed
        # shift by the same floor half-size observably different.
        y, z = np.ogrid[:h, :w]
        background = background[(y-h//2) % h, (z-w//2) % w]
    return x/(x.mean()+background+1.e-6)


@pytest.mark.parametrize('shape', [(35, 49), (42, 36), (13, 5), (1, 28), (23, 1)])
def test_original_inputs_numpy_background_and_subsets(shape):
    assert challenger.PARENT == 'Q11' and challenger.NAMES == NAMES
    rgb = _rgb(*shape)
    original = Spectral(rgb.clone())
    h = original.maps({'Q11'})['Q11']
    a = gauss(original.maps({'Q02'})['Q02'].square(), 2)
    c = original.maps({'Q06'})['Q06']
    expected = dict(RingPhase=_reference(h), RingShift=_reference(h, shift=True),
                    BoxPhase=_reference(h, box=True), RingLap=_reference(a),
                    LapEnergy=a.numpy(), RingChroma=_reference(c))
    query = Spectral(rgb.clone())
    result = challenger.compute(NAMES[::-1], query)
    assert tuple(result) == NAMES[::-1]
    assert torch.equal(result['LapEnergy'].view(torch.int32), a.view(torch.int32))
    for name, x in result.items():
        assert x.shape == shape and x.dtype == torch.float32 and x.is_contiguous()
        assert torch.isfinite(x).all() and x.min() >= 0
        np.testing.assert_allclose(x.numpy(), expected[name], rtol=4.e-6, atol=1.e-8, err_msg=name)
        one = challenger.compute([name], Spectral(rgb.clone()))
        assert tuple(one) == (name,) and torch.equal(one[name], x)
    for subset in (NAMES[::2], NAMES[1::2], ('BoxPhase', 'RingShift', 'RingPhase')):
        packet = challenger.compute(subset, query)
        assert tuple(packet) == subset
        assert all(torch.equal(packet[k], result[k]) for k in subset)
    # Calls on the same query must not modify cached spectra, colors or inputs.
    assert torch.equal(query.rgb, rgb)
    assert torch.equal(query.maps({'Q11'})['Q11'], h)
    assert torch.equal(query.maps({'Q06'})['Q06'], c)


def test_guard_limits_corners_and_shift_polarity(monkeypatch):
    # Inject a known response after Q11 to isolate the denominator. The centre
    # is excluded from the ring. The endpoints at 8 and 16 are both included.
    q = Spectral(_rgb(67, 73))
    x = torch.zeros_like(q.y)
    x[33, 36] = 2.
    x[33, 43] = 4.    # radius 7
    x[33, 44] = 8.    # radius 8
    x[17, 20] = 16.   # radius 16 on both axes
    x[50, 36] = 32.   # radius 17
    x[0, 0] = 1.
    x[8, 8] = 3.
    x[9, 3] = 7.
    monkeypatch.setattr(q, 'maps', lambda names: {'Q11': x.clone()})
    result = challenger.compute(NAMES[:3], q)
    mean = x.double().mean().item()
    ring, box, shift = result['RingPhase'], result['BoxPhase'], result['RingShift']
    assert ring[33, 36].item() == pytest.approx(2/(mean+24/864+1.e-6), rel=2.e-6)
    assert box[33, 36].item() == pytest.approx(2/(mean+30/1089+1.e-6), rel=2.e-6)
    # Reflection counts both interior impulses four times at (0,0).
    corner = 40/864
    assert ring[0, 0].item() == pytest.approx(1/(mean+corner+1.e-6), rel=2.e-6)
    assert shift[33, 36].item() == pytest.approx(2/(mean+corner+1.e-6), rel=2.e-6)
    assert torch.equal(shift > 0, x > 0)
    np.testing.assert_allclose(shift.numpy(), _reference(x, shift=True), rtol=4.e-6, atol=1.e-8)


def test_epsilon_is_added_to_the_denominator(monkeypatch):
    q = Spectral(_rgb(11, 14))
    x = torch.full_like(q.y, 2.e-7)
    monkeypatch.setattr(q, 'maps', lambda names: {'Q11': x.clone()})
    result = challenger.compute(NAMES[:3], q)
    for v in result.values():
        torch.testing.assert_close(v, torch.full_like(x, 1/7), rtol=3.e-6, atol=0)


@pytest.mark.parametrize('color', [(0., 0., 0.), (1., 1., 1.), (.7, .25, .4)])
def test_constant_rgb(color):
    q = Spectral(torch.tensor(color)[:, None, None].expand(3, 21, 23).clone())
    assert all(not v.any() for v in challenger.compute(NAMES, q).values())


def test_grayscale_chroma_and_low_energy_laplacian():
    rgb = (_rgb(23, 37)[:1]*1.e-4).expand(3, -1, -1).clone()
    values = challenger.compute(NAMES, Spectral(rgb))
    assert not values['RingChroma'].any()
    assert 0 < values['LapEnergy'].max() < 1.e-6
    np.testing.assert_allclose(values['RingLap'].numpy(), _reference(values['LapEnergy']),
                               rtol=4.e-6, atol=1.e-11)


def test_reject_invalid_requests_and_autocast():
    q = Spectral(_rgb(7, 13))
    for names in ([], ['Q11'], ['RingPhase', 'RingPhase']):
        with pytest.raises(ValueError):
            challenger.compute(names, q)
    for rgb in (q.rgb.double(), q.rgb[:1], q.rgb[:, :0], q.rgb[0],
                torch.full_like(q.rgb, float('nan')), torch.full_like(q.rgb, float('inf'))):
        with pytest.raises(ValueError):
            challenger.compute(NAMES, Spectral(rgb))
    with torch.autocast('cpu'), pytest.raises(ValueError):
        challenger.compute(NAMES, q)
