"""CPU-only, synthetic checks for E002 normal context operators."""
import json

import numpy as np
import pytest
import torch

from explore import context as ctx
from signalops.spectral import Spectral


def image(seed, shape=(97, 111)):
    return Spectral(torch.rand((3, *shape), generator=torch.Generator().manual_seed(seed)))


def methods(k):
    return [name for name, spec in ctx.SPECS.items() if spec['k'] == k]


def test_specs_and_exclusions():
    json.dumps(ctx.SPECS, allow_nan=False)
    assert len(ctx.SPECS) == 26
    for name, spec in ctx.SPECS.items():
        assert name.startswith(f"K{spec['k']}ctx")
        assert all(ctx.SPECS[n]['k'] == spec['k'] and n != name for n in spec['controls'])
    q = image(4)
    refs = [ctx.prepare(image(1))]
    for names, bank in [([], refs), (methods(4) + methods(16), refs),
                        (methods(4), refs * 2), (methods(16), refs * 4)]:
        with pytest.raises(ValueError):
            ctx.compute(names, q, bank)
    # Same number of windows but different effective pixels is not a valid alignment.
    with pytest.raises(ValueError, match='size'):
        ctx.compute(methods(4), image(7, (98, 111)), refs)


@pytest.mark.parametrize('shape', [(1, 1), (1, 37), (15, 3), (32, 32), (97, 105)])
def test_constant_ties_and_shape(shape):
    q = Spectral(torch.tensor([0.3, 0.8, 0.1])[:, None, None].expand(3, *shape).clone())
    row = ctx.prepare(q)
    maps, diag = ctx.compute(methods(4), q, [row] * 4)
    assert diag['ring_nonzero'] == 0
    if min(shape) < 16:
        assert diag['ring_empty_windows'] == diag['windows']
    for value in maps.values():
        assert value.shape == shape and value.dtype == torch.float32 and value.is_contiguous()
        assert torch.count_nonzero(value) == 0
    assert all(t.dtype == torch.float32 for t in row)


def test_full_dft_and_independent_spatial_parseval():
    im = image(11, (64, 80))
    _, _, total, shape, scrambled, chroma = ctx.prepare(im)
    raw = im.y.numpy().astype(np.float64)
    axis = np.hanning(32)
    h = axis[:, None] * axis[None, :]
    denom = (h**2).sum()
    f = np.fft.fftfreq(32)
    r = np.hypot(f[None, :], f[:, None])
    labels = np.digitize(r, [1/32, 1/8, 1/4]) - 1
    random = ctx._scrambled_labels()
    assert random[0, 0] == -1
    assert not np.array_equal(labels, random)
    assert np.array_equal(np.bincount((random + 1).ravel()), np.bincount((labels + 1).ravel()))
    opposite = (-np.arange(32)) % 32
    assert np.array_equal(random, random[np.ix_(opposite, opposite)])
    assert np.array_equal(random[::16, ::16], labels[::16, ::16])
    q06 = im.maps({'Q06'})['Q06'].double().numpy()
    for i in range(3):
        for j in range(4):
            tile = np.s_[16*i:16*i+32, 16*j:16*j+32]
            x = raw[tile]
            u = (x - x.mean()) * h
            e = abs(np.fft.fft2(u, norm='ortho'))**2 / denom
            expected = ((u - u.mean())**2).sum() / denom
            np.testing.assert_allclose(e[labels >= 0].sum(), expected, rtol=1e-13)
            np.testing.assert_allclose(total[0, i, j], np.log(expected + 3e-6), atol=1.5e-6)
            c = np.log(((q06[tile] * h)**2).sum() / denom + 1e-6)
            np.testing.assert_allclose(chroma[0, i, j], c, atol=1.5e-6)
            for mask, feature in ((labels, shape), (random, scrambled)):
                a, b, c = np.log([e[mask == k].sum() + 1e-6 for k in range(3)])
                want = [(a - b) / np.sqrt(2), (a + b - 2*c) / np.sqrt(6)]
                np.testing.assert_allclose(feature[:, i, j], want, atol=2e-6)


def brute_ring(q, banks, shape):
    """Explicit coordinates and common support, independent of unfold, masking and gather."""
    ny, nx = np.array(q.shape[-2:]) - 1
    indices = np.empty((len(banks), ny, nx), dtype=np.int64)
    count = np.empty((ny, nx), dtype=np.int64)
    for i in range(ny):
        for j in range(nx):
            candidates = [(i, j)] + [(y, x) for y in range(max(i-1, 0), min(i+2, ny))
                                     for x in range(max(j-1, 0), min(j+2, nx)) if (y, x) != (i, j)]
            offsets = [(dy, dx) for dy in range(-1, 3) for dx in range(-1, 3)
                       if not (dy in [0, 1] and dx in [0, 1])
                       and all(0 <= y+dy < shape[0]//16 and 0 <= x+dx < shape[1]//16
                               for y, x in candidates)]
            count[i, j] = len(offsets)
            for ri, b in enumerate(banks):
                scores = [sum(np.square(q[:, i+dy, j+dx] - b[:, y+dy, x+dx]).sum()
                              for dy, dx in offsets) for y, x in candidates]
                yy, xx = candidates[np.argmin(scores)]
                indices[ri, i, j] = yy * nx + xx
    return indices, count


@pytest.mark.parametrize('shape', [(31, 45), (84, 101), (144, 112)])
def test_exhaustive_search_and_common_support(shape):
    q = ctx._cells(image(1, shape))
    bank = torch.stack([ctx._cells(image(seed, shape)) for seed in range(2, 5)])
    actual, count, _ = ctx._match(q, bank, shape)
    expected, visible = brute_ring(q.double().numpy(), bank.double().numpy(), shape)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(count, visible)
    # No padded cell can steer a valid match.
    if shape[0] % 16:
        bank[:, :, -1] = 999
    if shape[1] % 16:
        bank[:, :, :, -1] = -999
    np.testing.assert_array_equal(ctx._match(q, bank, shape)[0], expected)


def test_known_translation_and_excluded_center():
    shape = (160, 176)
    ref = image(10, shape)
    shifted = Spectral(ref.rgb.roll((16, -16), (-2, -1)))
    bank = ctx._cells(ref)[None]
    actual, count, source = ctx._match(ctx._cells(shifted), bank, shape)
    inside = count == 12
    assert int(inside.sum()) > 10
    expected = source - source.shape[1] + 1
    assert torch.equal(actual[0, inside], expected[inside])
    # A drastic change only in this center must not influence its chosen reference.
    altered = shifted.rgb.clone()
    altered[:, 64:96, 64:96] = 1
    changed = ctx._match(ctx._cells(Spectral(altered)), bank, shape)[0]
    assert changed[0, 4, 4] == actual[0, 4, 4]
    out, diag = ctx.compute(['K4ctxSameF', 'K4ctxRingF'], shifted, [ctx.prepare(ref)])
    assert diag['ring_nonzero'] > 0
    assert out['K4ctxSameF'][80, 80] > 0
    assert abs(float(out['K4ctxRingF'][80, 80])) < 1e-5


@pytest.mark.parametrize('k,n', [(4, 1), (4, 3), (4, 4), (16, 15), (16, 16)])
def test_joint_and_individual_calls_are_identical(k, n):
    q = image(0)
    refs = [ctx.prepare(image(i+1)) for i in range(n)]
    names = methods(k)
    maps, diag = ctx.compute(names, q, refs)
    json.dumps(diag, allow_nan=False)
    assert diag['references'] == n and diag['nominal_k'] == k
    assert list(maps) == names
    for group in ([name] for name in names):
        other, _ = ctx.compute(group, q, refs)
        assert list(other) == group and torch.equal(maps[group[0]], other[group[0]])
    for i in range(0, len(names), 5):
        group = names[i:i+5][::-1]
        other, _ = ctx.compute(group, q, refs)
        assert all(torch.equal(other[name], maps[name]) for name in group)
    for value in maps.values():
        assert value.shape == q.y.shape and value.dtype == torch.float32 and value.is_contiguous()
        assert torch.isfinite(value).all() and value.min() >= 0
    if n == 1:
        assert torch.equal(maps['K4ctxRingJoint'], maps['K4ctxRingInd'])
        assert torch.equal(maps['K4ctxRingJoint'], maps['K4ctxRingShift'])


def test_joint_product_and_cyclic_wrong_pairs():
    d = {key: torch.tensor(values)[:, None, None] for key, values in {
        'T': [0., 2., 4., 6.], 'Z': [0., 1., 1., 0.], 'C': [0., 3., 2., 1.]}.items()}
    a = np.exp(-np.array([0., 3., 5., 6.]))
    b = np.exp(-np.array([0., 3., 2., 1.]))
    for key, value in {'RingJoint': a * b, 'RingInd': np.outer(a, b),
                       'RingShift': a * np.roll(b, -1)}.items():
        np.testing.assert_allclose(ctx._pool(key, d), -np.log(value.mean()), atol=2e-7)
    assert ctx._pool('RingJoint', d) < ctx._pool('RingInd', d) < ctx._pool('RingShift', d)


def test_leave_one_group_out_no_cached_contribution():
    frames = [image(i, (65, 69)) for i in range(4)]
    prepared = [ctx.prepare(im) for im in frames]
    names = ['K4ctxSameT', 'K4ctxRingJoint', 'K4ctxRingShift']
    for held, q in enumerate(frames):
        train = [i for i in range(4) if i != held]
        refs = [prepared[i] for i in train]
        got, diag = ctx.compute(names, q, refs)
        assert diag['references'] == 3
        # Check a full map against direct pooling of exactly the remaining groups.
        totals = torch.stack([prepared[i][2][0] for i in train])
        want = -torch.exp(-(totals - prepared[held][2][0]).abs()).mean(0).log()
        torch.testing.assert_close(got[names[0]], q.fill(want, 32), atol=2e-7, rtol=1e-6)
        # Another intervening call with unrelated RGB cannot affect the leave-out result.
        ctx.compute(names, image(92, (65, 69)), prepared)
        fresh, _ = ctx.compute(names, q, [ctx.prepare(frames[i]) for i in train])
        assert all(torch.equal(got[name], fresh[name]) for name in names)


def test_query_dependencies(monkeypatch):
    q = image(17)
    refs = [ctx.prepare(image(0))]
    def unused(*args, **kwargs):
        raise AssertionError('unrequested dependency')
    monkeypatch.setattr(torch.fft, 'rfft2', unused)
    monkeypatch.setattr(q, 'maps', unused)
    ctx.compute(['K4ctxRingT', 'K4ctxRingRGB'], q, refs)
    monkeypatch.setattr(ctx, '_cells', unused)
    ctx.compute(['K4ctxSameT'], q, refs)


def test_every_operator_against_direct_reference_pooling_and_pixel_fill():
    """Independent reference indexing, feature distances, all 13 formulas and overlap counts."""
    shape = (83, 105)
    q = image(404, shape)
    query = [t.double().numpy() for t in ctx.prepare(q)]
    bank = [ctx.prepare(image(200+i, shape)) for i in range(4)]
    arrays = [[t.double().numpy() for t in row] for row in bank]
    coords, _ = brute_ring(query[1], [r[1] for r in arrays], shape)
    names = methods(4)
    got, _ = ctx.compute(names, q, bank)
    expected = {name: np.zeros(shape) for name in names}
    hits = np.zeros(shape)
    _, ny, nx = query[2].shape
    def vector(row, i, j):
        return [row[1][:3, i:i+2, j:j+2].ravel(), *(a[:, i, j] for a in row[2:])]
    def soft(d):
        return -np.log(np.exp(-d).mean())
    for y in range(ny):
        for x in range(nx):
            center = vector(query, y, x)
            patch = np.s_[y*16:y*16+32, x*16:x*16+32]
            hits[patch] += 1
            for ring in (False, True):
                distances = []
                for r, row in enumerate(arrays):
                    i, j = divmod(coords[r, y, x], nx) if ring else (y, x)
                    distances.append([np.sqrt(np.mean((a-b)**2))
                                      for a, b in zip(center, vector(row, i, j))])
                rgb, t, z, rand, c = np.array(distances).T
                variants = {'T': soft(t), 'F': soft(t+z), 'Rand': soft(t+rand)}
                if ring:
                    variants.update(RGB=soft(rgb), C=soft(c), TC=soft(t+c),
                                    Joint=soft(t+z+c), Ind=soft(t+z)+soft(c),
                                    Shift=soft(t+z+np.roll(c, -1)), RandC=soft(t+rand+c))
                prefix = 'K4ctxRing' if ring else 'K4ctxSame'
                for method, score in variants.items():
                    expected[prefix + method][patch] += score
    for name in names:
        np.testing.assert_allclose(got[name], expected[name] / hits, atol=3e-7, rtol=1e-6)
