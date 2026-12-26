"""CPU-only rank oracles and synthetic E002 receipts. No real workers or dataset access."""
from __future__ import annotations

import hashlib
import math
import sys

import numpy as np
import pytest
import torch

from redistribution import pixel as px
from signalops import dispatch, pixels
from signalops.provenance import canonical, digest, read, sha, write


def brute(positive, background):
    """Direct Cartesian products and sorted order statistic, independent of searchsorted."""
    p, n = len(positive), len(background)
    wins = int((positive[:, None] > background).sum())
    ties = int((positive[:, None] == background).sum())
    cutoff = sorted(background, reverse=True)[math.ceil(n/100)-1]
    bg_above, bg_equal = int((background > cutoff).sum()), int((background == cutoff).sum())
    proportion = (n/100 - bg_above)/bg_equal
    above, equal = int((positive > cutoff).sum()), int((positive == cutoff).sum())
    hit = np.where(positive > cutoff, 1., np.where(positive == cutoff, proportion, 0.))
    return dict(pixels=p, background=n, wins=wins, ties=ties,
                win=wins/(p*n), tie=ties/(p*n), auc=(wins+.5*ties)/(p*n),
                bg_threshold=float(cutoff), bg_above=bg_above, bg_equal=bg_equal,
                above=above, equal=equal, top01=hit.mean())


@pytest.mark.parametrize('n', [1, 7, 99, 100, 101, 150, 199, 200, 201, 332, 1201])
def test_fractional_threshold_ties_and_exact_boundary(n):
    bg = np.zeros(n, dtype=np.float32)
    bg[:1] = 9.
    bg[1:6] = 7.
    around = np.float32(7.)
    pos = np.array([10., 9., np.nextafter(around, np.float32(8)), 7., 7., 3., 0., -0.], np.float32)
    scores = torch.from_numpy(np.concatenate([pos, bg])).reshape(1, -1)
    original = scores.clone()
    rows = px._rank(scores, torch.arange(len(pos)), (len(pos),))
    assert rows[0] == pytest.approx(brute(pos, bg), abs=1e-14)
    assert scores.numpy().tobytes() == original.numpy().tobytes()
    if n == 150:
        assert rows[0]['top01'] == (3+.2)/8


def test_disjoint_membership_nested_boxes_diagonal_connectivity_and_frame_edge():
    outer = np.zeros((16, 19), bool)
    outer[[1, 12], 2:14] = True
    outer[1:13, [2, 13]] = True
    inner = np.zeros_like(outer)
    inner[5, 6] = inner[6, 7] = True
    edge = np.zeros_like(outer)
    edge[-1, -1] = True
    mask = outer | inner | edge
    coords, sizes = px._components(mask)
    assert sizes == (int(outer.sum()), 2, 1)
    assert np.array_equal(np.sort(coords), np.flatnonzero(mask))
    arr = np.random.default_rng(43).integers(0, 6, mask.shape).astype(np.float32)
    arr[edge] = 40.
    rows = px._rank(torch.from_numpy(arr), torch.from_numpy(coords), sizes)
    for actual, component in zip(rows, (outer, inner, edge), strict=True):
        assert actual == pytest.approx(brute(arr[component], arr[~mask]), abs=1e-14)
    assert rows[-1]['win'] == rows[-1]['top01'] == 1.


@pytest.mark.parametrize('value,expected', [(0., (0., 0., 0., 0.)), (1., (0., 1., .5, .01)),
                                             (2., (1., 0., 1., 1.))])
def test_worst_flat_and_perfect_maps_including_pair_counts_over_32_bits(value, expected):
    scores = torch.ones((300, 500))
    scores[:100] = value
    row, = px._rank(scores, torch.arange(50000), (50000,))
    assert tuple(row[v] for v in ('win', 'tie', 'auc', 'top01')) == expected
    assert row['wins'] == 5_000_000_000 * expected[0]
    assert row['ties'] == 5_000_000_000 * expected[1]


@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -float('inf'), -1.])
def test_invalid_maps_and_degenerate_masks_fail_instead_of_dropping(invalid):
    for index in (1, 3):  # Foreground and background.
        scores = torch.zeros(2, 3)
        scores[0 if index < 3 else 1, index % 3] = invalid
        with pytest.raises(ValueError, match='nonfinite or negative'):
            px._rank(scores, torch.tensor([1]), (1,))
    for mask in (np.ones((2, 3), bool), np.zeros((2, 3), bool)):
        with pytest.raises(ValueError, match='mask'):
            px._components(mask)


@pytest.fixture
def packet(tmp_path, monkeypatch):
    """Simulate an original AP receipt, maintaining the actual sealed_predictions/positives checks."""
    monkeypatch.setattr(px, 'ROOT', tmp_path)
    monkeypatch.setattr(dispatch, 'TASKS', tmp_path / 'tasks')
    h, w = 40, 62
    uids = ['normal', 'tiny_a', 'other', 'tiny_b']
    methods = ['dark', 'flat', 'varied']
    masks = {u: np.zeros((h, w), bool) for u in uids}
    masks['tiny_a'][0, 0] = masks['tiny_a'][1, 1] = masks['tiny_a'][13, 9] = True
    masks['other'][9:23, 4:8] = True
    masks['tiny_b'][-1, -1] = True
    rows = {u: dict(uid=u, role='dev', tiny=u.startswith('tiny'), label=int(mask.any()),
                    category='sample', width=w, height=h, mask_pixels=int(mask.sum()),
                    rgb_sha256=digest(u), mask_sha256=digest(mask.tolist())) for u, mask in masks.items()}
    # The worker checks coverage of the full roster but must only load this packet's masks.
    unused = [f'other-category-{i}' for i in range(922)]
    rows.update({u: dict(role='dev', category='other', tiny=i < 386) for i, u in enumerate(unused)})
    pool = dict(sample=dict(width=w, height=h, queries=uids, cal=['cal']), other=dict(queries=unused))
    write(tmp_path/'meta/pool.json', pool)
    write(tmp_path/'meta/prepared.json', dict(scope=digest(pool)))
    projected, loaded = [], []

    def load(row):
        loaded.append(row['uid'])
        return masks[row['uid']]

    def restore(source, height, width):
        # This CPU stub verifies the common projection call, order, shape and image indexing.
        assert source.device.type == 'cpu' and source.dtype == torch.float32 and source.is_contiguous()
        assert source.shape == (h//2, w//2) and (height, width) == (h, w)
        projected.append(1)
        return source.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)

    monkeypatch.setattr(pixels, 'source', lambda: rows)
    monkeypatch.setattr(pixels.data, 'load_mask', load)
    monkeypatch.setattr(pixels, 'to_native', restore)

    def key(u):
        return dict(uid=u, rgb=digest(u), effective=digest([u, 'effective']))

    req = dict(arm='M', size=[w//2, h//2], native=[w, h], support=[key('cal')],
               queries=[key(u) for u in uids], methods=methods, protocol='synthetic')
    job = dict(request=req, task=digest(['quality', req]))
    directory = dispatch.task_dir(job) / 'attempt'
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    write(directory/'request.json', req)
    shape = (len(uids), h//2, w//2)
    maps = dict(flat=np.zeros(shape, np.float32), dark=np.ones(shape, np.float32),
                varied=np.random.default_rng(1).integers(0, 7, shape).astype(np.float32))
    maps['dark'][3, -1, -1] = 0.
    for m, values in maps.items():
        values.tofile(scratch/(m+'.f32'))
    preds = [dict(uid='cal', effective=key('cal')['effective'], failed=False, scores={m: 0. for m in methods})]
    for i, u in enumerate(uids):
        records = {m: dict(map_sha256=hashlib.sha256(maps[m][i].tobytes()).hexdigest()) for m in methods}
        preds.append(dict(uid=u, effective=key(u)['effective'], methods=records, failed=False))
    (directory/'pred.jsonl').write_bytes(b''.join(canonical(p)+b'\n' for p in preds))
    write(directory/'seal.json', dict(request=digest(req), files={'pred.jsonl': sha(directory/'pred.jsonl')}))

    def original(folder, temp):
        assert temp == scratch and folder == directory
        assert pixels.sealed_predictions(folder) == (req, preds)
        pos, n, gt = pixels.positives(tuple(uids))
        result = dict(seal=sha(folder/'seal.json'), ap={m: .123 for m in methods}, n=len(uids),
                      pixels=n, positive=len(pos), gt=gt, peak=1729, time=dict(seconds=1.5))
        write(folder/'pixel.json', result)
        return result

    for f in (pixels.positives, px._development, px._layout):
        f.cache_clear()
    yield directory, scratch, original, job, maps, masks, loaded, projected, rows
    for f in (pixels.positives, px._development, px._layout):
        f.cache_clear()


def test_packet_order_alignment_ap_retention_and_acceptance(packet):
    directory, scratch, base, job, maps, masks, loaded, projected, _ = packet
    old = {}

    def original(folder, temp):
        assert not loaded and not projected
        old.update(base(folder, temp))
        return old

    result = px.score(directory, scratch, original=original, device='cpu')
    assert result == read(directory/'pixel.json')
    assert {k: v for k, v in result.items() if k != 'ranking'} == old
    assert loaded == ['tiny_a', 'other', 'tiny_b'] and len(projected) == 6
    ranking = result['ranking']
    assert ranking['version'] == 'component_bg_v1'
    assert (ranking['images'], ranking['regions']) == (2, 3)
    assert set(ranking['methods']) == set(maps)
    for m, records in ranking['methods'].items():
        assert [(r['uid'], r['component'], r['pixels']) for r in records] == [
            ('tiny_a', 1, 2), ('tiny_a', 2, 1), ('tiny_b', 1, 1)]
        for row, i in zip(records, (1, 1, 3), strict=True):
            mask = masks[row['uid']]
            scores = maps[m][i].repeat(2, axis=0).repeat(2, axis=1)
            foreground = scores[mask]
            if i == 1:
                foreground = foreground[:2] if row['component'] == 1 else foreground[-1:]
            expected = brute(foreground, scores[~mask])
            assert {key: row[key] for key in expected} == pytest.approx(expected, abs=1e-14)
    # The one low-scoring effective pixel covers the defect and three background pixels.
    missed = ranking['methods']['dark'][-1]
    assert (missed['wins'], missed['ties'], missed['top01']) == (0, 3, 0.)
    assert missed['auc'] == 1.5 / missed['background']
    assert all(r['top01'] == .01 for r in ranking['methods']['flat'])
    proof = dict(request=digest(job['request']), attempt=directory.name,
                 files={p.name: sha(p) for p in directory.iterdir()})
    write(directory/'done.json', proof)
    write(directory.parent/'accepted.json', proof)
    assert dispatch.completed(job)
    with pytest.raises(ValueError, match='existing pixel receipt'):
        px.score(directory, scratch, original=original, device='cpu')
    assert dispatch.completed(job)


@pytest.mark.parametrize('damage,message', [('bytes', 'bytes differ'), ('length', 'incomplete scratch'),
                                             ('receipt', 'receipt or seal'), ('seal', 'fingerprint changed')])
def test_failure_after_ap_never_publishes_partial_ranking(packet, damage, message):
    directory, scratch, base, *_ = packet

    def original(folder, temp):
        receipt = base(folder, temp)
        if damage == 'bytes':
            with (temp/'varied.f32').open('r+b') as f:
                f.seek(-4, 2)
                f.write(np.float32(499).tobytes())
        elif damage == 'length':
            (temp/'dark.f32').write_bytes(b'truncated')
        elif damage == 'seal':
            (folder/'pred.jsonl').write_bytes(b'bad seal')
        else:
            receipt['n'] -= 1
        return receipt

    with pytest.raises(ValueError, match=message):
        px.score(directory, scratch, original=original, device='cpu')
    assert 'ranking' not in read(directory/'pixel.json')
    assert not (directory.parent/'accepted.json').exists()


@pytest.mark.parametrize('case', ['not-dev', 'wrong-order', 'wrong-size', 'changed-roster'])
def test_non_development_packets_rejected_before_ap_or_masks(packet, case):
    directory, scratch, original, job, _, _, loaded, projected, rows = packet
    req = job['request']
    if case == 'not-dev':
        rows['tiny_b']['role'] = 'confirm'
    elif case == 'changed-roster':
        write(px.ROOT/'meta/pool.json', {})
    else:
        if case == 'wrong-order':
            req['queries'].reverse()
        else:
            req['native'].reverse()
        write(directory/'request.json', req)
    with pytest.raises(ValueError, match='development'):
        px.score(directory, scratch, original=original, device='cpu')
    assert not loaded and not projected and not (directory/'pixel.json').exists()


def test_module_patch_is_local_to_the_pixel_service(monkeypatch):
    original = pixels.score
    monkeypatch.setattr(sys, 'argv', ['redistribution.pixel', 'quality'])
    with pytest.raises(SystemExit):
        px.main()
    assert pixels.score is original

    def service():
        assert pixels.score.func is px.score and pixels.score.keywords['original'] is original
        raise RuntimeError('fixture exit')

    monkeypatch.setattr(sys, 'argv', ['redistribution.pixel', 'pixel'])
    monkeypatch.setattr(px.worker, 'main', service)
    with pytest.raises(RuntimeError, match='fixture exit'):
        px.main()
    assert pixels.score is original
