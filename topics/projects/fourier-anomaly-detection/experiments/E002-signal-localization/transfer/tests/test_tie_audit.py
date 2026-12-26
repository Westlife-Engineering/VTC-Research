"""Temporary synthetic masks and sealed integer grids, without a real Run or GPU."""
from hashlib import sha256
import json
import zlib

import numpy as np
from PIL import Image
import pytest

from signalops import windows
from signalops.provenance import canonical, digest, read, sha, write
from transfer import pixels, tie_audit


def _entry(uid, w, h, method, stream):
    image = np.zeros((h, w), dtype=np.float32)
    if method != 'flat':
        image[0, 0] = image[-1, -1] = 1.
        if method == 'unique':
            image[0, 1] = 1.
    # With at most three hot pixels the cutoff is always 0. All lower
    # positions receive the same strictly fractional boundary weight.
    parts = [[image.sum(), (image == 0).sum(), int(not image.any()), 0]]
    for area, _ in windows.AREAS:
        count = windows.rectangle_counts(image > 0, w, h, area)
        parts.append(np.column_stack((count, windows.side(w, h, area)**2-count)).ravel())
    blob = zlib.compress(np.concatenate(parts).astype('<i4').tobytes())
    pos = stream.tell()
    stream.write(blob)
    return dict(windows=windows.cpu_select(image, uid, windows.AREAS), empty=not image.any(),
                integrals=[pos, len(blob)])


def _seal(folder, preds, gt, tiny, *, extra=0):
    req = read(folder/'request.json')
    (folder/'pred.jsonl').write_bytes(b''.join(canonical(p)+b'\n' for p in preds))
    write(folder/'seal.json', dict(request=digest(req), queries=len(req['queries']), support=len(req['support']),
          methods=req['methods'], files={k:sha(folder/k) for k in ('pred.jsonl', 'grid.z')}))
    write(folder/'pixel.json', dict(seal=sha(folder/'seal.json'), n=len(req['queries']), gt=gt,
                                     tiny=tiny, regions=2*tiny+extra))
    proof = dict(kind='quality', task=folder.parent.name, request=digest(req), attempt=folder.name,
                 files={k:sha(folder/k) for k in ('request.json','seal.json','pixel.json','grid.z','pred.jsonl')})
    write(folder/'done.json', proof)
    write(folder.parent/'accepted.json', proof)


def _sample(root, monkeypatch, *, tiny=True, arm='M'):
    monkeypatch.setattr(pixels, 'DB', root)
    roster, cal, queries, folders = {}, [], [], []
    gt = sha256()
    frames = [(23, 24, []), (23, 24, []), (23, 24, [(3, 4), (4, 5)])]
    if tiny:
        frames += [(36, 24, [(0, 0), (23, 35)]), (42, 40, [(8, 8), (9, 9), (10, 10), (20, 20)])]
    for i, (w, h, points) in enumerate(frames):
        uid = f'{i:064x}'
        key = dict(uid=uid, width=w, height=h, sha256=digest(uid))
        fields = dict(effective=digest([arm, uid]), size=[w, h])
        rgb = digest(['rgb', uid])
        frame = dict(**key, rgb=rgb, arms={arm:fields})
        (queries if i else cal).append(dict(**key, rgb=rgb, **fields))
        path = root/(uid+'.png')
        # Only tiny images have accessible files. Opening any other mask fails.
        if i >= 3:
            mask = np.zeros((h, w), dtype=np.uint8)
            for xy in points:
                mask[xy] = 255
            Image.fromarray(mask).save(path)
        row = dict(**key, frame=frame, fold='A', db='sample', category='class', group=uid,
                   role='query' if i else 'cal', split='test' if i else 'train',
                   pixels=len(points), positive=bool(points), tiny=i >= 3, mask=path.name,
                   mask_sha=sha(path) if i >= 3 else None)
        roster[uid] = row
        if i:
            gt.update(f"{uid}/{row['mask_sha']}/{row['pixels']}\n".encode())
    for stage, methods in [('A0', ['flat', 'swap']), ('A1', ['unique'])]:
        req = dict(round=stage, protocol=digest(stage), methods=methods, arm=arm, support=cal, queries=queries)
        folder = root/digest(['quality', req])/'accepted-attempt'
        write(folder/'request.json', req)
        preds = []
        with (folder/'grid.z').open('wb') as f:
            for i, k in enumerate(cal+queries):
                record = dict(uid=k['uid'], effective=k['effective'], failed=False)
                if i:
                    record['methods'] = {m:_entry(k['uid'], k['width'], k['height'], m, f) for m in methods}
                else:
                    record['scores'] = {m:0. for m in methods}
                preds.append(record)
        _seal(folder, preds, gt.hexdigest(), 2 if tiny else 0)
        folders.append(folder)
    return folders, roster


def test_flat_grid_exact_conditional_probability(tmp_path, monkeypatch):
    folders, roster = _sample(tmp_path, monkeypatch)
    rows = tie_audit.audit(folders, roster, ['flat'])
    json.dumps(rows, allow_nan=False)
    assert len(rows) == 2 and all(r['method'] == 'flat' and r['domains'] == 2 for r in rows)
    r = rows[0]
    assert int(r['uid'], 16) == 3
    # Two singleton domains at opposite corners. Only the first and last
    # raster positions can touch them. Enumerate every disjoint pair directly.
    x, y, s, _ = windows.grid(36, 24, 10)
    legal = (abs(x[:, None]-x) >= s) | (abs(y[:, None]-y) >= s)
    active = np.zeros(len(x), int)
    active[[0, -1]] = 1
    covered = (active[:, None]+active)/2
    absent = covered == 0
    for arr, field in [(covered, 'expected_coverage'), (absent, 'expected_miss')]:
        avg = ((arr*legal).sum(1)/legal.sum(1)).mean()
        assert r[field] == pytest.approx(avg, abs=1.e-14, rel=0)
        assert abs(avg-arr[legal].mean()) > 1.e-6
        assert r[field.replace('expected_', 'random_')] == pytest.approx(arr[legal].mean(), abs=1.e-14)
    assert r['ceiling'] == covered[legal].max()
    assert r['ambiguous'] and r['first'] == len(x)
    assert r['ordered'] == legal.sum() == 2*r['unordered']
    assert (r['min_coverage'], r['max_coverage'], r['min_miss'], r['max_miss']) == (0, 1, 0, 1)


def test_order_only_ties_and_partial_hit(tmp_path, monkeypatch):
    folders, roster = _sample(tmp_path, monkeypatch)
    for row in roster.values():
        del row['frame']
    rows = tie_audit.audit(folders, roster, ['unique', 'swap'])
    assert [r['method'] for r in rows] == ['unique', 'swap']*2
    for r in rows:
        swapped = r['method'] == 'swap'
        assert r['ambiguous'] == swapped and r['unordered'] == 1
        assert r['first'] == r['ordered'] == (2 if swapped else 1)
        # Second mask touches the first square with 1/3 of its diagonal
        # domain. Nothing is half covered, yet this is not a complete miss.
        expected = float(int(r['uid'], 16) == 3)
        assert r['coverage'] == r['min_coverage'] == r['max_coverage'] == r['expected_coverage'] == expected
        assert r['miss'] == r['expected_miss'] == r['min_miss'] == r['max_miss'] == 0


def test_no_tiny(tmp_path, monkeypatch):
    folders, roster = _sample(tmp_path, monkeypatch, tiny=False)
    assert tie_audit.audit(folders, roster, ['unique']) == []


@pytest.mark.parametrize('problem', ['missing','repeat','wrong_arm','mask','frame','seal','stale','offset',
                                     'coords','density','ties','domain_count','tampered_header','tampered_count'])
def test_reject_incomplete_or_changed(tmp_path, monkeypatch, problem):
    folders, roster = _sample(tmp_path, monkeypatch, arm='L' if problem == 'wrong_arm' else 'M')
    path = folders[0]
    pred = [json.loads(line) for line in (path/'pred.jsonl').read_bytes().splitlines()]
    uid = pred[-1]['uid']
    entry = pred[-1]['methods']['flat']
    if problem == 'missing':
        folders.pop(0)
    elif problem == 'repeat':
        folders.append(path)
    elif problem == 'mask':
        (tmp_path/roster[uid]['mask']).write_bytes(b'changed')
    elif problem == 'frame':
        roster[uid]['frame']['rgb'] = digest('wrong')
    elif problem == 'stale':
        write(path.parent/'accepted.json', dict(read(path/'done.json'), attempt='stale'))
    elif problem == 'seal':
        (path/'pred.jsonl').write_bytes(b'')
    elif problem != 'wrong_arm':
        if problem == 'offset':
            entry['integrals'][0] -= 1
        elif problem in ('coords','density','ties'):
            entry['windows'][0][dict(coords=2, density=7, ties=9)[problem]] += 1
        elif problem in ('tampered_header', 'tampered_count'):
            start, length = entry['integrals']
            data = (path/'grid.z').read_bytes()
            raw = np.frombuffer(zlib.decompress(data[start:start+length]), dtype='<i4').copy()
            # Flip the error bit, or put a >cutoff pixel in a truly flat grid.
            raw[3 if problem == 'tampered_header' else 4] = 1
            blob = zlib.compress(raw.tobytes())
            entry['integrals'][1] = len(blob)
            pred[-1]['methods']['swap']['integrals'][0] += len(blob)-length
            (path/'grid.z').write_bytes(data[:start]+blob+data[start+length:])
        px = read(path/'pixel.json')
        _seal(path, pred, px['gt'], 2, extra=int(problem == 'domain_count'))
    with pytest.raises((AssertionError, ValueError)):
        tie_audit.audit(folders, roster, ['flat'])
