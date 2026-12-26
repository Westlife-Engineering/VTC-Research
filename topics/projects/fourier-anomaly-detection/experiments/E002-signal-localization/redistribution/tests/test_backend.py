"""Small CPU-only oracles for development migration checks."""
from __future__ import annotations

import hashlib
import io
import zlib

import numpy as np
import pytest
from PIL import Image

from redistribution import backend as b
from redistribution.backend_ap import native_maps, exact_ap
from signalops import frontend
from signalops.provenance import canonical, digest, sha, write
from signalops.windows import grid


@pytest.mark.parametrize('values', [[1, 2, 2, 2, 3, 3], [0, -0., 0, -0., -0., 0],
                                    [1, np.nextafter(np.float32(1),np.float32(2)), 1, 2, 0, 2]])
def test_ap_native_map_hash_and_tie_groups(tmp_path, values):
    scores = np.array(values, np.float32).reshape(2, 1, 3)
    mask = np.array([[[0, 1, 0]], [[1, 1, 0]]], bool)
    source, pred = {}, []
    for i, image in enumerate(scores):
        source[i] = dict(mask_sha256='test', mask_pixels=int(mask[i].sum()), label=1, mask=mask[i])
        pred.append(dict(uid=i, methods=dict(Q01=dict(map_sha256=hashlib.sha256(image).hexdigest()))))
    path = tmp_path/'Q01.f32'
    scores.tofile(path)
    args = path, pred, source, lambda row:row['mask'], (3, 1), 'Q01'
    actual = native_maps(*args)
    # Every foreground pixel contributes precision after its entire global tie.
    oracle = np.mean([mask[scores >= p].mean() for p in scores[mask]])
    assert actual['ap'] == pytest.approx(oracle, abs=1e-15)
    assert actual['positive_levels'] == len(set(scores[mask]))
    assert actual['pixels'] == 6 and actual['positive'] == 3
    pred[-1]['methods']['Q01']['map_sha256'] = 'corrupt'
    with pytest.raises(ValueError, match='differs from seal'):
        native_maps(*args)
    path.write_bytes(b'')
    with pytest.raises(ValueError, match='length'):
        native_maps(*args)


@pytest.mark.parametrize('n', [0, 4])
def test_ap_undefined(n):
    with pytest.raises(ValueError):
        exact_ap(np.ones(4), np.ones(n))


def test_support_order_and_effective_hash(tmp_path):
    keys = [dict(uid=str(i), effective=str(i), rgb=str(i)) for i in range(3)]
    req = dict(arm='M', size=[16, 12], native=[32, 24], methods=['Q01'], op='Q01',
               support=keys[:2], queries=keys[2:], reference=[])
    write(tmp_path/'request.json', req)
    path = tmp_path/'pred.jsonl'
    path.write_bytes(b''.join(canonical(dict(**k, failed=False))+b'\n' for k in keys))
    write(tmp_path/'seal.json', dict(request=digest(req), files={'pred.jsonl':sha(path)}))
    write(tmp_path/'pixel.json', dict(seal=sha(tmp_path/'seal.json'), n=1))
    spec = dict(width=32, height=24, cal=['0', '1'], queries=['2'])
    pixels = {u:dict(rgb=u, shapes=dict(M=dict(width=16, height=12, rgb=u))) for u in '012'}
    args = tmp_path, 'test', 'M', 'Q01', {'test':spec}, pixels
    assert b.packet(*args)[0] == req
    spec['cal'].reverse()
    with pytest.raises(AssertionError):
        b.packet(*args)
    spec['cal'].reverse()
    pixels['2']['shapes']['M']['rgb'] = 'corrupt'
    with pytest.raises(AssertionError):
        b.packet(*args)


def test_flat_tie_replay_and_density():
    w, h = 131, 79
    uid = 'a'*64
    pair = b.cpu_select(np.zeros((h,w), np.float32), uid)[0]
    assert min(pair[9:]) > 1 and pair[7:9] == [.01, .01]
    x, _, s, _ = grid(w,h,10)
    packed = np.array([0, w*h, 1, 0]+[0, s*s]*len(x), dtype='<i4')
    raw = zlib.compress(packed.tobytes())
    entry = dict(integrals=[0, len(raw)])
    assert b.tied_replay(io.BytesIO(raw), uid, (w,h), entry, pair)
    pair[7] += .01
    with pytest.raises(AssertionError):
        b.tied_replay(io.BytesIO(raw), uid, (w,h), entry, pair)


def test_independent_native_mask_and_bidirectional_changes():
    mask = np.zeros((8,10), bool)
    mask[0,0] = mask[1,1] = mask[7,9] = True
    cpu = dict(window=[10,10,0,0,2,0,1], opened=True)
    gpu = dict(window=[10,10,9,7,3,0,1], opened=False)
    assert b.coverage(mask, [cpu,gpu]) == [2,1]
    assert cpu['covered'] == [True,False] and gpu['covered'] == [False,True]
    delta = b.transitions([(cpu,gpu)])
    assert delta['covered'] == dict(neither=0, gained=1, lost=1, both=0)
    assert delta['gated'] == dict(neither=1, gained=0, lost=1, both=0)
    assert delta['touching']['both'] == 1 and delta['opened']['lost'] == 1


def test_cpu_calibration_and_strict_opening(tmp_path,monkeypatch):
    monkeypatch.setattr(frontend, 'ROOT', tmp_path)
    (tmp_path/'rgb').mkdir()
    array = np.random.default_rng(42).integers(0,256,(81,123,3), dtype=np.uint8)
    image = Image.fromarray(array)
    size = [72,53]
    spec = dict(cal=[digest(i) for i in range(19)], queries=[digest('query')])
    def key(uid):
        np.save(tmp_path/'rgb'/(uid+'.npy'),array)
        return dict(uid=uid, rgb=b.rgb_hash(image), effective=b.rgb_hash(b.resize(image,size)))
    req = dict(arm='M', size=size, native=list(image.size), support=list(map(key,spec['cal'])),
               queries=list(map(key,spec['queries'])))
    u, cpu = b.reference((req['queries'][0], req['native'], size, True))
    assert set(cpu) == {'Q01','Q11'}
    gpu = {}
    for m, result in cpu.items():
        assert result['score'] > 0
        gpu[m] = {uid:dict(score=result['score']) for uid in spec['cal']}
        gpu[m][u] = dict(**result,changed_key=False)
    class Inline:
        map = staticmethod(lambda fn, jobs, chunksize: map(fn,jobs))
    g = b.evaluate(Inline, {u:dict(tiny=False)}, spec, req, gpu)
    for m in cpu:
        assert g['cuts'][m]['order'] == 19 and g['cuts'][m]['abs_error'] == 0
        row = g['queries'][0][m]
        assert not row['cpu']['opened'] and not row['gpu']['opened']
        assert row['same_both'] and not row['density_pixels']
    assert b.threshold(list(range(43))) == 41
    with pytest.raises(AssertionError):
        b.threshold(list(range(18)))


@pytest.mark.parametrize('mode,passed', [('control', True), ('score', False), ('swapped', False),
                                         ('density', False), ('tie', True)])
def test_summary_gate(mode,passed):
    cpu = dict(score=1., window=[10,10,0,0,2,0,10,.12,.08,1,1])
    gpu = dict(score=1., window=cpu['window'].copy(), changed_key=False)
    if mode == 'score':
        gpu['score'] += 2e-5
    if mode == 'swapped':
        gpu['window'][2:6] = [2,0,0,0]
    if mode == 'density':
        gpu['window'][7] += .021
    if mode == 'tie':
        gpu['window'][10] = 2
        gpu['changed_key'] = True
    row = {m:b.comparison(cpu, gpu) for m in b.METHODS}
    summary = b.summarize([dict(cal=[],queries=[row])], False)
    assert summary['passed'] is passed
    assert summary['Q01']['tie_counts_changed'] == summary['Q11']['changed_key'] == int(mode == 'tie')
    canonical(summary)


def test_full_summary_denominators_and_cross_method_progress():
    """A synthetic cohort catches lost denominators and offsets that cancel in a mean."""
    def row(n):
        pair = dict(score=1., window=[10,10,0,0,20,0,10,.12,.08,1,1], opened=True)
        r = {}
        for m in b.METHODS:
            values = dict(pair)
            if n:
                values.update(covered=[m == 'Q01', m == 'Q11'] + [False]*(n-2), miss=False)
                r['areas'] = [1]*n
            r[m] = b.comparison(values, dict(**values,changed_key=False))
        return r
    query = [row(n) for n in [3]*8 + [2]*380 + [0]*538]
    cal = {m:b.comparison(dict(score=0.),dict(score=0.)) for m in b.METHODS}
    g = dict(cal=[cal]*234, queries=query, cuts={m:dict(within=True) for m in b.METHODS})
    summary = b.summarize([g], True)
    assert summary['passed']
    assert summary['Q01_to_Q11']['cpu']['covered'] == dict(neither=8,gained=388,lost=388,both=0)
    assert summary['Q01']['cpu_to_gpu']['opened']['both'] == 926
    canonical(summary)
    query[0]['Q11']['gpu']['opened'] = False
    assert not b.summarize([g], True)['passed']
    query.pop()
    with pytest.raises(AssertionError):
        b.summarize([g], True)
