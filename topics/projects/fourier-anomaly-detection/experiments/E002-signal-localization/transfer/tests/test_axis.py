"""CPU-only synthetic checks for the shared direction and the E002 H parent path."""
import pytest
import torch

from harmonics import local
from signalops.spectral import Spectral, _zero_mean, mirror_pad
from transfer import axis


ORIGINAL = {
    'AxisPhase': 'Harmonic', 'AxisShift': 'HarmonicShift',
    'AxisOne': 'HarmonicOne', 'AxisThree': 'HarmonicThree',
    'AxisCoherent': 'HarmonicCoherent', 'AxisWeight': 'HarmonicWeight',
}


def query(h=35, w=42):
    return Spectral(torch.rand(3, h, w, generator=torch.Generator().manual_seed(57)))


def exhaustive(q):
    """Materialise all six parent responses and gather by one common argmax."""
    y = _zero_mean(q.y)
    fft = torch.fft.fft2(mirror_pad(y, 32, 32, 32, 32), norm='ortho')
    fx, fy, _, radial = local._log_bank(*fft.shape, y)
    table = []
    for angle in range(0, 180, 30):
        pair = local._responses(fft, fx, fy, radial[:2], angle)
        table.append(local._readouts(*pair, local.READOUTS))
    stacked = {name: torch.stack([d[parent] for d in table]) for name, parent in ORIGINAL.items()}
    chosen = stacked['AxisWeight'].argmax(dim=0, keepdim=True)
    return {k: v.gather(0, chosen)[0] for k, v in stacked.items()}


@pytest.mark.parametrize('shape', [(35, 42), (39, 37), (8, 9), (1, 23), (17, 1)])
def test_exhaustive_direction_parent_and_packets(shape):
    q = query(*shape)
    assert axis.NAMES == tuple(ORIGINAL)
    result = axis.compute(axis.NAMES[::-1], q)
    assert tuple(result) == axis.NAMES[::-1]
    expected = exhaustive(q)
    parent, _ = local.compute(local.READOUTS, q)
    for name, source in ORIGINAL.items():
        x = result[name]
        assert x.dtype == torch.float32 and x.shape == shape and x.is_contiguous()
        assert torch.isfinite(x).all() and x.min() >= 0
        assert torch.equal(x, expected[name])
        assert (x <= parent[source]).all()
        if name == 'AxisWeight':
            assert torch.equal(x.view(torch.int32), parent[source].view(torch.int32))
    if min(shape) > 16:
        assert (result['AxisPhase'] < parent['Harmonic']).any()
    for names in ([n] for n in axis.NAMES):
        one = axis.compute(names, Spectral(q.rgb.clone()))
        assert tuple(one) == tuple(names)
        assert torch.equal(one[names[0]], result[names[0]])
    for names in (axis.NAMES[::2], axis.NAMES[1::2], ('AxisCoherent', 'AxisPhase')):
        packet = axis.compute(names, q)
        assert tuple(packet) == names
        assert all(torch.equal(packet[n], result[n]) for n in names)


def test_later_winner_then_tie_keeps_same_direction_throughout_ring(monkeypatch):
    # Most pixels select 0 degrees. At the centre, directions 60 and 90 have
    # equal weights and opposite fine phases. Only 60 has aligned double phase.
    def analytic_pair(spectrum, fx, fy, radial, angle):
        z4 = torch.ones(45, 47, dtype=torch.complex64)
        z8 = torch.ones_like(z4)
        if angle == 0:
            z4.fill_(-2.)
            z8.fill_(2.)
        if angle in (60, 90):
            z8[22, 23] = 3j
            z4[22, 23] = -3 if angle == 60 else 3
        return z4, z8

    monkeypatch.setattr(local, '_responses', analytic_pair)
    q = query(45, 47)
    actual = axis.compute(axis.NAMES, q)
    # At 60 degrees ring beta=1. The fine phase shifted in from (0,0) is +1.
    expected = dict(AxisWeight=3, AxisCoherent=3, AxisPhase=0, AxisOne=3, AxisThree=3, AxisShift=6)
    for name, value in expected.items():
        assert actual[name][22, 23] == value
    assert actual['AxisWeight'][22, 31] == 2
    assert local.compute(['Harmonic'], q, audit=False)[0]['Harmonic'][22, 23] == 6


def test_suppressed_and_empty_ring(monkeypatch):
    eps = torch.tensor(1.e-6)
    above = torch.nextafter(eps, torch.tensor(1.))

    def weak_pair(spectrum, fx, fy, radial, angle):
        z4 = torch.zeros(45, 47, dtype=torch.complex64)
        z4[22, 22:25] = torch.stack((eps/2, eps, above))
        return z4, torch.ones_like(z4)

    monkeypatch.setattr(local, '_responses', weak_pair)
    actual = axis.compute(axis.NAMES, query(45, 47))
    assert actual['AxisWeight'][22, 24] == above
    assert torch.count_nonzero(actual['AxisWeight']) == 1
    assert all(not x.any() for name, x in actual.items() if name != 'AxisWeight')


@pytest.mark.parametrize('value', [0., .31, 1.])
def test_constant(value):
    maps = axis.compute(axis.NAMES, Spectral(torch.full((3, 7, 9), value)))
    assert all(not x.any() for x in maps.values())


def test_reject_invalid_requests():
    for names in ([], ['Harmonic'], ['AxisPhase', 'AxisPhase']):
        with pytest.raises(ValueError):
            axis.compute(names, query())
    for rgb in (torch.zeros(3, 9, 9, dtype=torch.float64), torch.ones(1, 9, 9),
                torch.empty(3, 0, 5), torch.full((3, 9, 9), float('nan'))):
        with pytest.raises(ValueError):
            axis.compute(axis.NAMES, Spectral(rgb))
    with torch.autocast('cpu'), pytest.raises(ValueError):
        axis.compute(axis.NAMES, query())
