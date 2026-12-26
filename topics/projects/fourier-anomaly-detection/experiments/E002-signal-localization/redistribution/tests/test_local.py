"""CPU-only oracle for the two response sources, local spectra, controls and overlap fill."""
import json

import numpy as np
import pytest
import torch

from explore import placement
from redistribution import local
from signalops.spectral import Spectral, gauss


def image(shape=(89, 109)):
    return Spectral(torch.rand((3, *shape), generator=torch.Generator().manual_seed(701)))


def masks():
    """Enumerate full-grid orbits and permute their binary labels independently."""
    low = np.hypot(np.fft.fftfreq(32)[:, None], np.fft.fftfreq(32)[None, :]) < 1/8
    random = low.copy()
    pairs = []
    for i, j in np.ndindex(32, 32):
        opposite = (-i % 32, -j % 32)
        if (i, j) < opposite:
            pairs.append(((i, j), opposite))
    assert len(pairs) == 510
    labels = np.random.Generator(np.random.PCG64(42)).permutation([low[a] for a, _ in pairs])
    for (a, b), v in zip(pairs, labels):
        random[a] = random[b] = v
    return low, random


def oracle(response):
    """Full complex DFT of each rectangular window and explicit coverage counts."""
    h, w = response.shape
    rows, cols = (max(1, (n+15)//16 - 1) for n in [h, w])
    a = np.pad(response.double().numpy(), ((0, 16*(rows+1)-h), (0, 16*(cols+1)-w)),
               mode='reflect')
    low, shuffled = masks()
    grids = {k: np.zeros((rows, cols)) for k in (*local.READOUTS, 'dc_frac', 'shuffle_frac')}
    maps = {k: np.zeros((h, w)) for k in local.READOUTS}
    overlap = np.zeros((h, w))
    for y, x in np.ndindex(rows, cols):
        region = np.s_[16*y:16*y+32, 16*x:16*x+32]
        patch = a[region]
        e = abs(np.fft.fft2(patch, norm='ortho'))**2
        total = e.sum()
        np.testing.assert_allclose(total, (patch**2).sum(), rtol=1e-13)
        rms = np.sqrt(total/1024)
        d = total if total else 1
        f, r, dc = e[low].sum()/d, e[shuffled].sum()/d, e[0, 0]/d
        scores = dict(Low=rms*f, Shuffle=rms*r, DC=rms*dc, Fraction=f, RMS=rms,
                      dc_frac=dc, shuffle_frac=r)
        overlap[region] += 1
        for key, value in scores.items():
            grids[key][y, x] = value
            if key in maps:
                maps[key][region] += value
    assert overlap.min() >= 1 and overlap.max() <= 4
    return grids, {key: m/overlap for key, m in maps.items()}


def test_registration_controls_and_rejections():
    packets = (('DPhaseLow', 'DPhaseShuffle', 'DPhaseDC', 'DPhaseRMS', 'DPhaseFraction'),
               ('DLapLow', 'DLapShuffle', 'DLapDC', 'DLapRMS', 'DLapFraction'), ('FLapEnergy',))
    assert local.PACKETS == packets
    assert list(local.SPECS) == [name for group in packets for name in group]
    assert local.SPECS['FLapEnergy'] == placement.SPECS['FLapEnergy']
    assert set(local.SPECS['DPhaseLow']['controls']) == {'Q11', 'DLapLow', *packets[0][1:]}
    assert set(local.SPECS['DLapLow']['controls']) == {'FLapEnergy', *packets[1][1:]}
    json.dumps(local.SPECS, allow_nan=False)
    for name, spec in local.SPECS.items():
        assert spec['k'] == 0 and name not in spec['controls']
        assert set(spec['controls']) <= local.SPECS.keys() | {'Q11', 'Q02'}
    for names in ([], ['Q11'], ['DPhaseLow', 'DPhaseLow']):
        with pytest.raises(ValueError):
            local.compute(names, image())
    for rgb in (torch.ones((1, 32, 32)), torch.ones((3, 32, 32), dtype=torch.float64)):
        with pytest.raises(ValueError):
            local.compute(['DLapRMS'], Spectral(rgb))


def test_selected_conjugate_pairs_and_multiplicity():
    low, shuffled = masks()
    assert low.sum() == shuffled.sum() == 45
    assert low[0, 0] and shuffled[0, 0] and (low & shuffled).sum() == 1
    assert low[2, 3] and not low[3, 3] and not low[0, 4]
    # The two positive and negative row frequencies on the first and last column
    # are already included in a real half-spectrum. Interior columns count twice.
    for random, support in ((False, low), (True, shuffled)):
        expected = support[:, :17].astype(float)
        expected[0, 0] = 0
        expected[:, 1:-1] *= 2
        np.testing.assert_array_equal(local._ac_weights(random, torch.device('cpu')), expected)
        assert expected.sum() == 44


@pytest.mark.parametrize('i,j', [(0, 3), (2, 3), (-2, 3), (0, 4), (3, 3), (4, 0), (15, 0),
                                 (0, 16), (16, 0), (16, 16)])
def test_carriers_at_fixed_energy_and_cutoff(i, j):
    row, col = np.indices((32, 32))
    patch = 1 + 0.5*np.cos(2*np.pi*(i*row + j*col)/32)
    score, _ = local._grid(torch.tensor(patch, dtype=torch.float32), set(local.READOUTS))
    low, shuffle = masks()
    rms = np.sqrt(1.25 if i % 16 == j % 16 == 0 else 1.125)
    f = 1 if low[i, j] else 1/rms**2
    s = 1 if shuffle[i, j] else 1/rms**2
    for key, expected in dict(Low=rms*f, Shuffle=rms*s, DC=1/rms, RMS=rms, Fraction=f).items():
        assert score[key].item() == pytest.approx(expected, abs=4e-7)


@pytest.mark.parametrize('shape', [(1, 1), (1, 69), (83, 1), (2, 3), (17, 39), (32, 32),
                                   (33, 48), (79, 93), (128, 96)])
def test_maps_against_full_dft_and_manual_overlap(shape):
    q = image(shape)
    got, _ = local.compute(list(local.SPECS), q)
    original = q.maps({'Q11', 'Q02'})
    for tag, response in [('Phase', original['Q11']), ('Lap', gauss(original['Q02'].square(), 2))]:
        _, expected = oracle(response)
        for suffix, value in expected.items():
            np.testing.assert_allclose(got['D'+tag+suffix], value, rtol=2e-6, atol=6e-7)


@pytest.mark.parametrize('shape', [(1, 1), (15, 89), (89, 109), (144, 160)])
def test_packets_single_and_audited_outputs_match_exactly(shape):
    q = image(shape)
    all_maps, all_stats = local.compute(list(local.SPECS), q)
    replay, _ = placement.compute(['FLapEnergy'], Spectral(q.rgb.clone()))
    assert torch.equal(all_maps['FLapEnergy'], replay['FLapEnergy'])
    assert list(all_maps) == list(local.SPECS)
    for packet, source in zip(local.PACKETS, ['phase', 'lap', None]):
        names = list(reversed(packet))
        group, stats = local.compute(names, Spectral(q.rgb.clone()))
        assert list(group) == names
        assert set(stats) == ({f'd_{source}_{field}' for field in local.DIAG_FIELDS} if source else set())
        json.dumps(stats, allow_nan=False)
        assert all(all_stats[key] == v for key, v in stats.items())
        for m, value in group.items():
            assert value.shape == shape and value.dtype == torch.float32 and value.is_contiguous()
            assert torch.isfinite(value).all() and value.min() >= 0
            single, diagnostics = local.compute([m], Spectral(q.rgb.clone()), diagnostics=False)
            assert list(single) == [m] and diagnostics == {}
            assert torch.equal(value, single[m]) and torch.equal(value, all_maps[m])
            audited, metadata = local.compute([m], q)
            assert torch.equal(value, audited[m]) and stats == metadata


def test_all_1024_carriers_and_readout_direction():
    # Tile a period of every 32 x 32 carrier. Even output indices recover each pure carrier.
    i, j = np.indices((32, 32))
    phase = 2*np.pi*(i[:, :, None, None]*i + j[:, :, None, None]*j)/32
    patches = 1 + .5*np.cos(phase)
    tiled = torch.tensor(patches.transpose(0, 2, 1, 3).reshape(1024, 1024), dtype=torch.float32)
    got, _ = local._grid(tiled, set(local.READOUTS))
    low, shuffled = masks()
    rms = np.sqrt((patches**2).mean(axis=(-2, -1)))
    dc = patches.mean(axis=(-2, -1))**2 / rms**2
    expected = dict(RMS=rms, Low=np.where(low, rms, dc*rms), Shuffle=np.where(shuffled, rms, dc*rms),
                    DC=dc*rms, Fraction=np.where(low, 1., dc))
    for name, result in expected.items():
        np.testing.assert_allclose(got[name][::2, ::2], result, atol=4e-7, rtol=0)
    # Adjacent bins on the horizontal axis. The cutoff belongs to the shuffled mask only.
    assert got['Low'][0, 6] > got['Low'][0, 8]
    assert got['Shuffle'][0, 6] < got['Shuffle'][0, 8]
    assert got['RMS'][0, 6] == got['RMS'][0, 8]


@pytest.mark.parametrize('shape', [(1, 1), (17, 105), (67, 78)])
def test_constant_rgb_zero_response(shape):
    rgb = torch.tensor([.6, .1, .3])[:, None, None].expand(3, *shape).clone()
    maps, stats = local.compute(list(local.SPECS), Spectral(rgb))
    assert all(not value.any() for value in maps.values())
    for name, value in stats.items():
        if name.endswith('_windows'):
            assert value > 0
        else:
            assert value == 0


def test_constant_window_impulse_and_no_amplitude_floor():
    need = set(local.READOUTS)
    x = torch.full((64, 64), .125)
    values, stats = local._grid(x, need, True)
    assert all((v == (1 if k == 'Fraction' else .125)).all() for k, v in values.items())
    assert stats['nonzero'] == stats['windows'] == 9 and not stats['corr_valid']
    # Flat plateaus and isolated responses have identical RMS but different support.
    x.zero_()
    x[0, 0] = 4
    values, stats = local._grid(x, need, True)
    assert stats['windows'] == 9 and stats['nonzero'] == 1
    assert stats['corr_valid'] == 0 and stats['corr_rms_fraction'] == 0
    assert stats['rms_mean'] == pytest.approx(.125/9)
    assert stats['fraction_mean'] == pytest.approx(45/1024/9)
    for k, v in dict(RMS=.125, DC=.125/1024, Low=.125*45/1024, Shuffle=.125*45/1024,
                     Fraction=45/1024).items():
        assert values[k][0, 0] == v and torch.count_nonzero(values[k]) == 1
    # A weak plateau has fraction one, but the stronger impulse wins once RMS is included.
    weak, _ = local._grid(torch.full((32, 32), 2**-12), need)
    assert weak['Fraction'][0, 0] > values['Fraction'][0, 0]
    assert weak['Low'][0, 0] < values['Low'][0, 0]


def test_scaling_does_not_erase_weak_windows_or_overflow_strong_ones():
    x = torch.rand((67, 85), generator=torch.Generator().manual_seed(141))
    peak = torch.tensor([0., .75, 1., 1.99, 2., 2.**-90, 2.**80])
    expected = torch.tensor([0., .5, 1., 1., 2., 2.**-90, 2.**80])
    assert torch.equal(local._window_scale(peak), expected)
    base, stat = local._grid(x, set(local.READOUTS), True)
    for scale in (2.**-90, .5, 4., 2.**80):
        got, stats = local._grid(x*scale, set(local.READOUTS), True)
        assert stats['nonzero'] == stats['windows']
        assert stats['corr_rms_fraction'] == stat['corr_rms_fraction']
        assert np.isfinite(list(stats.values())).all()
        for key, value in got.items():
            want = base[key] if key == 'Fraction' else base[key]*scale
            assert torch.equal(value, want)


def test_stats_before_fill_and_pearson_excludes_empty_windows():
    x = torch.rand((86, 99), generator=torch.Generator().manual_seed(42))
    x[:48, :48] = 0
    x[48:, 48:] *= .25
    grids, _ = oracle(x)
    values, stats = local._grid(x, set(local.READOUTS), True)
    assert set(stats) == set(local.DIAG_FIELDS)
    assert all(type(stats[field]) is int for field in ('windows', 'nonzero', 'corr_valid'))
    rms, f = grids['RMS'], grids['Fraction']
    valid = rms > 0
    assert stats['nonzero'] == valid.sum() < stats['windows'] == rms.size
    assert stats['corr_valid'] == 1
    assert 0 <= stats['parseval_max_rel'] < 2e-6
    for name, grid in values.items():
        np.testing.assert_allclose(grid, grids[name], rtol=1e-6, atol=5e-7)
        assert stats[name.lower()+'_mean'] == pytest.approx(grids[name].mean(), abs=5e-7)
    expected = dict(rms_std=rms.std(), rms_max=rms.max(), fraction_std=f.std(),
                    dc_fraction_mean=grids['dc_frac'].mean(),
                    low_ac_fraction_mean=(f-grids['dc_frac']).mean(),
                    shuffle_fraction_mean=grids['shuffle_frac'].mean(),
                    corr_rms_fraction=np.corrcoef(rms[valid], f[valid])[0, 1])
    for key, number in expected.items():
        assert stats[key] == pytest.approx(number, abs=2e-6)
    assert not np.isclose(stats['corr_rms_fraction'], np.corrcoef(rms.ravel(), f.ravel())[0, 1])
    assert (values['DC'] <= values['Low']).all() and (values['Low'] <= values['RMS']).all()
    assert (values['DC'] <= values['Shuffle']).all() and (values['Shuffle'] <= values['RMS']).all()


def test_timed_calls_do_not_evaluate_other_readouts(monkeypatch):
    fft, weights = torch.fft.rfft2, local._ac_weights
    calls, masks_used = [], []
    def traced_fft(x, **kwargs):
        calls.append(tuple(x.shape[-2:]))
        return fft(x, **kwargs)
    def traced_mask(random, device):
        masks_used.append(random)
        return weights(random, device)
    def no_diagnostics(*args, **kwargs):
        raise AssertionError('timing executed a diagnostic')
    monkeypatch.setattr(torch.fft, 'rfft2', traced_fft)
    monkeypatch.setattr(local, '_ac_weights', traced_mask)
    monkeypatch.setattr(local, '_statistics', no_diagnostics)
    for names in [*local.PACKETS, *([m] for m in local.SPECS)]:
        calls.clear()
        masks_used.clear()
        local.compute(names, image((77, 113)), diagnostics=False)
        expect_fft = [(141, 177)] if names[0].startswith('DPhase') else []
        expect_masks = []
        if any(m.endswith(('Low', 'Fraction')) for m in names):
            expect_masks.append(False)
        if any(m.endswith('Shuffle') for m in names):
            expect_masks.append(True)
        if expect_masks:
            expect_fft.append((32, 32))
        assert calls == expect_fft and masks_used == expect_masks
