"""CPU synthetic tests for the reference-index intervention, including cropped edge windows."""
import json

import numpy as np
import pytest
import torch

from binding import permutation as perm
from explore import context as ctx
from explore.tests.test_context import brute_ring
from signalops.spectral import Spectral


def image(seed, shape=(79, 98)):
    return Spectral(torch.rand((3, *shape), generator=torch.Generator().manual_seed(seed)))


def names_for(k):
    return [m for m, spec in perm.SPECS.items() if spec['k'] == k]


def test_registration_and_input_contract():
    json.dumps(perm.SPECS, allow_nan=False)
    assert perm.prepare is ctx.prepare
    for k in (4, 16):
        old = {f'K{k}ctx{p}{v}' for p in ('Same', 'Ring') for v in ('T', 'F', 'Rand')}
        new = {f'K{k}perm{v}{s:02d}' for v in ('T', 'F', 'Rand') for s in range(1, k)}
        assert set(names_for(k)) == old | new
        for name in old | new:
            spec = perm.SPECS[name]
            assert all(c != name and c in old for c in spec['controls'])
            if name in old:
                assert spec['setup'] == ctx.SPECS[name]['setup']
            else:
                assert spec['setup']['shift'] == int(name[-2:])
    q = image(0)
    row = perm.prepare(image(1))
    m = 'K4permF01'
    for names, refs in [([], [row]), ([m, m], [row]), ([m, 'K16permT01'], [row]),
                        (['K4permT04'], [row]), ([m], []), ([m], [row]*2)]:
        with pytest.raises(ValueError):
            perm.compute(names, q, refs)
    with pytest.raises(ValueError, match='size'):
        perm.compute([m], image(0, (80, 98)), [row])
    with pytest.raises(ValueError, match='FP32'):
        perm.compute([m], q, [tuple(t.double() for t in row)])


@pytest.mark.parametrize('k,n', [(4, 1), (4, 3), (4, 4), (16, 15), (16, 16)])
def test_bitwise_equivalence_of_replays_packets_and_timed_calls(k, n):
    q = image(0)
    refs = [perm.prepare(image(i+1)) for i in range(n)]
    names = names_for(k)
    originals, ring_diag = ctx.compute([m for m in names if m in ctx.SPECS], q, refs)
    # Mix Same, Ring and several shifts in a packet and split some shifts across packets.
    order = np.random.default_rng(2026).permutation(names).tolist()
    audits = {}
    for start in range(0, len(order), 5):
        group = order[start:start+5]
        maps, diag = perm.compute(group, q, refs)
        json.dumps(diag, allow_nan=False)
        assert list(maps) == group
        assert set(diag['shifts']) == {m[-2:] for m in group if 'perm' in m}
        if any('Same' not in m for m in group):
            assert all(diag[key] == v for key, v in ring_diag.items())
        for name, value in maps.items():
            assert value.dtype == torch.float32 and value.is_contiguous()
            assert value.shape == q.y.shape and torch.isfinite(value).all()
            timed, meta = perm.compute([name], q, refs, audit=False)
            assert set(meta) == {'references', 'nominal_k', 'windows'}
            assert torch.equal(timed[name], value)
            if name in originals:
                assert torch.equal(value, originals[name])
                continue
            single, audit = perm.compute([name], q, refs)
            assert torch.equal(value, single[name])
            s = name[-2:]
            record = diag['shifts'][s]
            assert record == audit['shifts'][s] == audits.setdefault(s, record)
            assert record['effective_shift'] == int(s) % n
            if int(s) % n == 0:
                assert record['changed'] == 0
                assert torch.equal(value, originals[perm.SPECS[name]['setup']['parent']])
    assert set(audits) == {f'{s:02d}' for s in range(1, k)}


@pytest.mark.parametrize('holdout', [False, True])
def test_direct_indexing_full_rotation_distances_and_pixel_fill(holdout):
    """Independent scalar indexing, no roll, batched gather, shared score or shared fill."""
    shape = (83, 105)
    frames = [image(i, shape) for i in range(4)]
    q = frames[1] if holdout else image(42, shape)
    refs = [perm.prepare(frame) for i, frame in enumerate(frames) if not holdout or i != 1]
    n = len(refs)
    query = [a.numpy() for a in perm.prepare(q)]
    bank = [[a.numpy() for a in row] for row in refs]
    coords, count = brute_ring(query[1].astype(float), [row[1].astype(float) for row in bank], shape)
    _, ny, nx = coords.shape
    pairs = n * ny * nx

    def distances(s):
        d = np.empty((3, n, ny, nx), np.float32)
        for r, reference in enumerate(bank):
            for y, x in np.ndindex(ny, nx):
                i, j = divmod(coords[(r+s) % n, y, x], nx)
                for b in range(3):
                    delta = query[b+2][:, y, x] - reference[b+2][:, i, j]
                    d[b, r, y, x] = np.sqrt(np.mean(delta**2))
        t, z, rand = d
        return {'T': t, 'Z': z, 'R': rand, 'TZ': t+z, 'TR': t+rand}

    bound = distances(0)
    total_changed = 0
    for shift in range(1, 4):
        wrong = distances(shift)
        methods = {f'K4perm{v}{shift:02d}': f for v, f in [('F', 'TZ'), ('T', 'T'), ('Rand', 'TR')]}
        maps, diag = perm.compute(list(methods), q, refs)
        assert diag['ring_valid_cells'] == count.sum()
        row = diag['shifts'][f'{shift:02d}']
        assert row['pairs'] == pairs
        assert row['changed'] == sum(np.count_nonzero(coords[i] != coords[(i+shift) % n])
                                     for i in range(n))
        total_changed += row['changed']
        for key, dist in bound.items():
            assert row[key] == dict(win=int((dist < wrong[key]).sum()),
                                    tie=int((dist == wrong[key]).sum()),
                                    loss=int((dist > wrong[key]).sum()))
        for name, field in methods.items():
            scores = -np.log(np.exp(-wrong[field].astype(float)).mean(axis=0))
            expected, hits = np.zeros(shape), np.zeros(shape)
            for y, x in np.ndindex(ny, nx):
                patch = np.s_[16*y:16*y+32, 16*x:16*x+32]
                expected[patch] += scores[y, x]
                hits[patch] += 1
            np.testing.assert_allclose(maps[name], expected / hits, atol=3e-7, rtol=1e-6)
    # Exactly one assignment per ordered pair of distinct rows across nonidentity shifts.
    assert total_changed == (coords[:, None] != coords[None, :]).sum() > 0


@pytest.mark.parametrize('shape', [(1, 1), (15, 57), (32, 32), (75, 145)])
def test_empty_ring_constant_ties_and_repeated_offsets(shape):
    q = Spectral(torch.full((3, *shape), 0.25))
    names = ['K4ctxRingF', 'K4permF01', 'K4permT02', 'K4permRand03']
    maps, diag = perm.compute(names, q, [perm.prepare(q)]*4)
    assert all(value.shape == shape and not value.any() for value in maps.values())
    assert diag['ring_nonzero'] == 0
    if min(shape) < 16 or shape == (32, 32):
        assert diag['ring_empty_windows'] == diag['windows']
    for row in diag['shifts'].values():
        assert row['changed'] == 0
        for key in perm.DISTANCES:
            assert row[key] == dict(win=0, tie=row['pairs'], loss=0)
    if min(shape) > 32:
        refs = [perm.prepare(image(1, shape))]*4
        maps, diag = perm.compute(names, image(2, shape), refs)
        assert diag['ring_nonzero'] > 0 and diag['shifts']['01']['changed'] == 0
        assert torch.equal(maps[names[0]], maps[names[1]])


def test_excluded_query_center_and_planted_translation():
    shape = (145, 173)
    q = image(74, shape)
    offsets = [(0, 0), (1, 0), (0, -1), (1, -1)]
    refs = [perm.prepare(Spectral(q.rgb.roll((16*i, 16*j), (-2, -1)))) for i, j in offsets]
    bank = torch.stack([row[1] for row in refs])
    coords, valid, src = ctx._match(ctx._cells(q), bank, shape)
    altered = q.rgb.clone()
    altered[:, 64:96, 64:96] = 0
    changed = ctx._match(ctx._cells(Spectral(altered)), bank, shape)[0]
    assert valid[4, 4] == 12
    for r, (dy, dx) in enumerate(offsets):
        assert coords[r, 4, 4] == src[4+dy, 4+dx] == changed[r, 4, 4]
    maps, _ = perm.compute(['K4ctxRingF', 'K4permF01'], q, refs)
    assert maps['K4ctxRingF'][80, 80] < 1e-5 < maps['K4permF01'][80, 80]


def test_single_timing_dependencies_and_shared_match(monkeypatch):
    q = image(80)
    refs = [perm.prepare(image(i)) for i in range(4)]
    need, calls = [], []
    features, match = ctx._features, ctx._match

    def inspect_features(query, keys):
        need.append(keys)
        return features(query, keys)

    def inspect_match(*args):
        calls.append(1)
        return match(*args)

    def unused(*args, **kwargs):
        raise AssertionError('Unrequested operation')

    monkeypatch.setattr(ctx, '_features', inspect_features)
    monkeypatch.setattr(ctx, '_match', inspect_match)
    perm.compute(['K4ctxRingT', 'K4permF01', 'K4permRand02', 'K4permT03'], q, refs)
    assert need == [{'cells', 'T', 'Z', 'R'}] and len(calls) == 1
    monkeypatch.setattr(perm, '_comparisons', unused)
    monkeypatch.setattr(perm, '_report', unused)
    monkeypatch.setattr(q, 'maps', unused)
    perm.compute(['K4permF02'], q, refs, audit=False)
    perm.compute(['K4permRand03'], q, refs, audit=False)
    monkeypatch.setattr(torch.fft, 'rfft2', unused)
    perm.compute(['K4permT02'], q, refs, audit=False)
    perm.compute(['K4ctxSameT'], q, refs, audit=False)
    assert need[1:] == [{'cells', 'T', 'Z'}, {'cells', 'T', 'R'}, {'cells', 'T'}, {'T'}]
    assert len(calls) == 4
