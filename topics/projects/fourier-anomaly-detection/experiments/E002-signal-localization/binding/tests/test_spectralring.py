"""CPU synthetic checks. The oracle uses a full complex FFT and explicit search coordinates."""
import json

import numpy as np
import pytest
import torch

from binding import spectralring as sr
from explore import context as ctx
from signalops.spectral import Spectral


def image(seed, shape=(83, 105)):
    return Spectral(torch.rand((3, *shape), generator=torch.Generator().manual_seed(seed)))


def names(k):
    return [f'K{k}find{a}Read{b}' for a in ('T', 'F', 'Rand') for b in ('T', 'F', 'Rand')]


def fields(q):
    return dict(zip(sr.FIELDS, sr.prepare(q)))


def test_specs_and_exclusions():
    json.dumps(sr.SPECS, allow_nan=False)
    assert sorted(sr.SPECS) == sorted(names(4) + names(16))
    for name, spec in sr.SPECS.items():
        a, b = (spec['setup'][key] for key in ('finder', 'reader'))
        assert name == f"K{spec['k']}find{a}Read{b}"
        for control in spec['controls']:
            c = sr.SPECS[control]
            assert c['k'] == spec['k']
            assert (a == c['setup']['finder']) != (b == c['setup']['reader'])
    q = image(11)
    row = sr.prepare(q)
    for methods, refs in [([], [row]), (names(4)*2, [row]), (names(4)+names(16), [row]),
                          (names(4), []), (names(4), [row]*2), (names(16), [row]*4),
                          (names(4), [ctx.prepare(q)]), (names(4), [tuple(t.double() for t in row)])]:
        with pytest.raises(ValueError):
            sr.compute(methods, q, refs)
    with pytest.raises(ValueError, match='size'):
        sr.compute(names(4), image(11, (84, 106)), [row])


def test_independent_full_spectrum_each_complete_cell():
    q = image(20)
    row = fields(q)
    center = ctx._features(q, {'T', 'Z', 'R', 'cells'})
    assert all(torch.equal(row[key], v) for key, v in center.items())
    y = q.y.double().numpy()
    # Independently enumerate full-grid conjugate orbits and permute their labels.
    labels = np.full((16, 16), -1)
    pairs = []
    for i, j in np.ndindex(16, 16):
        mate = (-i % 16, -j % 16)
        if (i, j) != (0, 0):
            r2 = min(i, 16-i)**2 + min(j, 16-j)**2
            labels[i, j] = int(r2 >= 4) + int(r2 >= 16)
        if (i, j) < mate:
            pairs.append(((i, j), mate))
    assert len(pairs) == 126
    rand = labels.copy()
    shuffled = np.random.Generator(np.random.PCG64(42)).permutation([labels[a] for a, _ in pairs])
    for (a, b), v in zip(pairs, shuffled):
        rand[a] = rand[b] = v
    assert not np.array_equal(rand, labels)
    np.testing.assert_array_equal(rand, sr._scrambled_labels())
    for mask in (rand, labels):
        np.testing.assert_array_equal(np.bincount((mask+1).ravel()), [1, 8, 36, 211])

    hann = np.outer(np.hanning(16), np.hanning(16))
    norm = (hann**2).sum()
    for i, j in np.ndindex(y.shape[0]//16, y.shape[1]//16):
        part = y[16*i:16*i+16, 16*j:16*j+16]
        u = (part - part.mean()) * hann
        energy = abs(np.fft.fft2(u, norm='ortho'))**2 / norm
        total = ((u - u.mean())**2).sum() / norm
        np.testing.assert_allclose(energy[labels >= 0].sum(), total, rtol=1e-13)
        np.testing.assert_allclose(row['outer_T'][0, i, j], np.log(total+3e-6), atol=1e-6)
        for mask, key in ((labels, 'outer_Z'), (rand, 'outer_R')):
            a, b, c = np.log([energy[mask == k].sum() + 1e-6 for k in range(3)])
            expected = [(a-b)/2, (a+b-2*c)/np.sqrt(12)]
            np.testing.assert_allclose(row[key][:, i, j], expected, atol=2e-6)
    for key in ('outer_T', 'outer_Z', 'outer_R'):
        assert not row[key][:, -1].any() and not row[key][:, :, -1].any()


def brute(q, refs, shape):
    """Use explicit support intersections, zero first, then row-major order."""
    ny, nx = [n-1 for n in q.shape[1:]]
    index = np.zeros((len(refs), ny, nx), dtype=int)
    count = np.zeros((ny, nx), dtype=int)
    for i, j in np.ndindex(ny, nx):
        candidates = [(i, j)] + [(u, v) for u in range(i-1, i+2) for v in range(j-1, j+2)
                                  if 0 <= u < ny and 0 <= v < nx and (u, v) != (i, j)]
        support = [(dy, dx) for dy in range(-1, 3) for dx in range(-1, 3)
                   if not (0 <= dy <= 1 and 0 <= dx <= 1)
                   and all(0 <= y+dy < shape[0]//16 and 0 <= x+dx < shape[1]//16
                           for y, x in candidates)]
        count[i, j] = len(support)
        for n, ref in enumerate(refs):
            cost = [sum(((q[:, i+dy, j+dx] - ref[:, y+dy, x+dx])**2).sum()
                        for dy, dx in support) for y, x in candidates]
            yy, xx = candidates[np.argmin(cost)]
            index[n, i, j] = yy * nx + xx
    return index, count


def test_all_arms_against_exhaustive_search_diagnostics_and_pixel_fill():
    q = image(11)
    shape = tuple(q.y.shape)
    bank = [sr.prepare(image(i+20)) for i in range(4)]
    maps, diag = sr.compute(names(4), q, bank)
    query = fields(q)
    arrays = [dict(zip(sr.FIELDS, r)) for r in bank]
    indices = {}
    for mode, keys in [('T', ['outer_T']), ('F', ['outer_T', 'outer_Z']),
                       ('Rand', ['outer_T', 'outer_R']), ('RGBSD', ['cells'])]:
        def cells(row):
            return np.concatenate([row[key].double().numpy() for key in keys], axis=0)
        index, count = brute(cells(query), [cells(row) for row in arrays], shape)
        indices[mode] = index
        ny, nx = count.shape
        dy = index // nx - np.arange(ny)[None, :, None]
        dx = index % nx - np.arange(nx)[None, None, :]
        assert diag['ring_pairs'] == index.size
        assert diag['ring_empty_windows'] == (count == 0).sum()
        assert diag['ring_valid_cells'] == count.sum()
        assert diag[f'ring_{mode}_nonzero'] == ((dy != 0) | (dx != 0)).sum()
        assert diag[f'ring_{mode}_diagonal'] == ((dy != 0) & (dx != 0)).sum()
        assert diag[f'ring_{mode}_dy'] == dy.sum() and diag[f'ring_{mode}_dx'] == dx.sum()
        if mode == 'RGBSD':
            continue
        expected = {reader: np.zeros(shape) for reader in ('T', 'F', 'Rand')}
        hits = np.zeros(shape)
        for i, j in np.ndindex(ny, nx):
            area = np.s_[16*i:16*i+32, 16*j:16*j+32]
            hits[area] += 1
            distances = []
            for n, ref in enumerate(arrays):
                y, x = divmod(index[n, i, j], nx)
                distances.append([np.sqrt(np.mean((query[k][:, i, j].double().numpy() -
                                                   ref[k][:, y, x].double().numpy())**2))
                                  for k in ('T', 'Z', 'R')])
            t, z, r = np.array(distances).T
            for key, d in [('T', t), ('F', t+z), ('Rand', t+r)]:
                expected[key][area] += -np.log(np.exp(-d).mean())
        for key in expected:
            np.testing.assert_allclose(maps[f'K4find{mode}Read{key}'], expected[key]/hits,
                                       rtol=1e-6, atol=3e-7)
    for a, b in sr.DIAG_PAIRS:
        assert diag[f'ring_{a}_vs_{b}_changed'] == (indices[a] != indices[b]).sum()


@pytest.mark.parametrize('shape', [(1, 1), (1, 97), (71, 14), (17, 19), (32, 32), (95, 101)])
def test_constant_and_identical_inputs(shape):
    flat = Spectral(torch.tensor([0.3, 0.8, 0.1])[:, None, None].expand(3, *shape).clone())
    for q in (flat, image(21, shape)):
        row = sr.prepare(q)
        assert tuple(row[0].tolist()) == shape and all(t.dtype == torch.float32 for t in row)
        maps, diag = sr.compute(names(4), q, [row]*4)
        if min(shape) < 16 or max(shape) <= 32:
            assert diag['ring_empty_windows'] == diag['windows']
        for finder in sr.FIND:
            assert diag[f'ring_{finder}_nonzero'] == 0
        assert all(v.shape == shape and not v.any() for v in maps.values())


def test_empty_ring_returns_same_center_even_for_unequal_inputs():
    shape = (7, 149)
    q, r = image(1, shape), image(2, shape)
    maps, diag = sr.compute(names(4), q, [sr.prepare(r)])
    assert diag['ring_empty_windows'] == diag['windows'] > 1
    for reader in sr.READ:
        name = 'K4ctxSame' + reader
        direct, _ = ctx.compute([name], q, [ctx.prepare(r)])
        assert all(torch.equal(maps[f'K4find{f}Read{reader}'], direct[name]) for f in sr.READ)


def test_translation_center_isolation_partial_cell_exclusion_and_ties():
    shape = (163, 185)
    r = image(18, shape)
    q = Spectral(r.rgb.roll((16, -16), (-2, -1)))
    changed = q.rgb.clone()
    changed[:, 64:96, 64:96] = 1
    modified = fields(Spectral(changed))
    changed = q.rgb.clone()
    changed[:, 160:] = 1
    changed[:, :, 176:] = 1
    edge = fields(Spectral(changed))
    query, ref = fields(q), fields(r)
    for mode in sr.READ:
        bank = sr._descriptor(ref, mode)[None]
        idx, count, source = ctx._match(sr._descriptor(query, mode), bank, shape)
        inside = count == 12
        assert inside.sum() > 10
        assert torch.equal(idx[0, inside], (source - source.shape[1] + 1)[inside])
        altered = ctx._match(sr._descriptor(modified, mode), bank, shape)[0]
        assert altered[0, 4, 4] == idx[0, 4, 4]
        assert torch.equal(idx, ctx._match(sr._descriptor(edge, mode), bank, shape)[0])
        bank[:, :, -1] = 999
        bank[:, :, :, -1] = -999
        assert torch.equal(idx, ctx._match(sr._descriptor(query, mode), bank, shape)[0])
    # A nonzero cost at offset zero. The first of several tied minima is at (-1,-1).
    cells = torch.zeros((3, 10, 10))
    bank = cells[None].clone()
    bank[0, 0, 3, 4] = 1
    index = ctx._match(cells, bank, (160, 160))[0]
    assert index[0, 4, 4] == 3*9 + 3


@pytest.mark.parametrize('k,n', [(4, 1), (4, 3), (4, 4), (16, 15), (16, 16)])
def test_packet_and_single_exact_equality(k, n):
    q = image(101)
    bank = [sr.prepare(image(i)) for i in range(n)]
    maps, diag = sr.compute(names(k), q, bank)
    assert list(maps) == names(k)
    assert diag['references'] == n and diag['nominal_k'] == k
    json.dumps(diag, allow_nan=False)
    for m, value in maps.items():
        single, _ = sr.compute([m], Spectral(q.rgb.clone()), bank, audit=False)
        assert torch.equal(single[m], value)
        assert value.shape == q.y.shape and value.dtype == torch.float32 and value.is_contiguous()
        assert torch.isfinite(value).all() and value.min() >= 0
    for chunk in (names(k)[::2], names(k)[1::2][::-1]):
        other, stats = sr.compute(chunk, q, bank)
        assert stats == diag and list(other) == chunk
        assert all(torch.equal(maps[m], other[m]) for m in chunk)


def test_holdout_and_query_dependencies(monkeypatch):
    images = [image(i) for i in range(4)]
    bank = [sr.prepare(q) for q in images]
    for n, q in enumerate(images):
        held, _ = sr.compute(names(4), q, bank[:n] + bank[n+1:])
        fresh, _ = sr.compute(names(4), q, [sr.prepare(r) for r in images if r is not q])
        assert all(torch.equal(held[m], fresh[m]) for m in names(4))

    calls = []
    fft = torch.fft.rfft2
    def record(x, **kwargs):
        calls.append(x.shape[-1])
        return fft(x, **kwargs)
    def unused(*args, **kwargs):
        raise AssertionError('unrequested dependency')
    monkeypatch.setattr(torch.fft, 'rfft2', record)
    monkeypatch.setattr(ctx, '_cells', unused)
    monkeypatch.setattr(q, 'maps', unused)
    for m, sizes in [('TReadT', []), ('FReadT', [16]), ('TReadRand', [32]),
                     ('RandReadF', [16, 32])]:
        calls.clear()
        sr.compute(['K4find' + m], q, bank, audit=False)
        assert sorted(calls) == sizes
