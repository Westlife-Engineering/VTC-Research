"""Minimal sealed CPU fixture, with no data or task paths outside pytest's scratch."""
import hashlib
import json

import pandas as pd
import pytest
import torch

from binding import bankcheck as bc
from binding import permutation as pm, spectralring as sr
from signalops import dispatch
from signalops.provenance import canonical, digest, read, sha, write
from signalops.spectral import Spectral


@pytest.fixture(scope='module')
def synthetic_maps():
    size = (105, 83)
    gen = torch.Generator().manual_seed(713)

    def image():
        return Spectral(torch.rand((3, *size[::-1]), generator=gen))

    q = image()
    bank = [image() for _ in range(16)]
    features = {module: [module.prepare(b) for b in bank] for module in (pm, sr)}
    outputs = {}
    for k, ops in bc.OPS.items():
        for op in ops:
            module = pm if op in pm.SPECS else sr
            for held in (False, True):
                n = k-int(held)
                maps, diag = module.compute(bc.PACKS[op], q, features[module][:n])
                if held:
                    values = {m: dict(mean=float(v.mean()), top=float(v.max())) for m, v in maps.items()}
                else:
                    values = {m: dict(score=float(v.max()), empty=False,
                                      map_sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest(),
                                      windows=[[a, h, 0, 0, 51, 26, 18, .3, .2, 1, 1] for a, h in bc.AREAS])
                              for m, v in maps.items()}
                outputs[op, held] = values, diag
    return list(size), outputs


def reseal(path):
    seal = read(path / 'seal.json')
    seal['files'] = {name: sha(path / name) for name in ('pred.jsonl', 'heldout.json', 'grid.z')}
    write(path / 'seal.json', seal)


@pytest.fixture
def packets(tmp_path, monkeypatch, synthetic_maps):
    monkeypatch.setattr(bc, 'ARMS', 'H')
    monkeypatch.setattr(dispatch, 'TASKS', tmp_path / 'tasks')
    size, outputs = synthetic_maps
    scope = dict(db='db1', width=size[0], height=size[1], bank=[f'bank-{i}' for i in range(16)],
                 queries=[f'item-{i}' for i in range(7)], cal=['calibration-image'])

    def key(uid):
        return dict(uid=uid, rgb=digest(uid), effective=digest(uid))

    jobs, images, paths = [], [], {}
    for k, ops in bc.OPS.items():
        refs = scope['bank'][:k]
        for op in ops:
            names = bc.PACKS[op]
            req = dict(protocol='synthetic', arm='H', op=op, methods=names, native=size, size=size,
                       reference=list(map(key, refs)), support=list(map(key, scope['cal'])),
                       queries=list(map(key, scope['queries'])))
            task = digest(['quality', req])
            jobs.append(dict(cat='sample', kind='quality', arm='H', methods=names, op=op, task=task))
            path = paths[op] = dispatch.TASKS / task / 'attempt'
            write(path.parent / 'accepted.json', dict(attempt=path.name))
            write(path / 'request.json', req)
            write(path / 'seal.json', dict(request=digest(req), methods=names, support=1,
                                           queries=7, reference=dict(uids=refs)))
            (path / 'grid.z').write_bytes(b'fixture')
            values, diag = outputs[op, True]
            write(path / 'heldout.json', [
                dict(uid=uid, train=refs[:i]+refs[i+1:], diagnostics=diag,
                     values={m: dict(mean=v['mean']+i, top=v['top']+i) for m, v in values.items()})
                for i, uid in enumerate(refs)])
            values, diag = outputs[op, False]
            preds = []
            for i, uid in enumerate(scope['cal'] + scope['queries']):
                p = dict(uid=uid, failed=False, effective=digest(uid), meta=dict(diagnostics=diag))
                if i:
                    p['methods'] = values
                    for m, v in values.items():
                        images.append(dict(uid=uid, group=f'item-group-{max(i, 2)}', method=m, db='db1',
                                           category='sample', arm='H', ref=f'K{k}', area=10, hot=1,
                                           kind='tiny' if i < 7 else 'normal', empty=False, score=v['score'],
                                           **dict(zip(bc.WINDOW, v['windows'][0][2:]))))
                else:
                    p['scores'] = {m: v['score'] for m, v in values.items()}
                preds.append(canonical(p) + b'\n')
            (path / 'pred.jsonl').write_bytes(b''.join(preds))
            reseal(path)
    jobs.append(dict(op='Q01'))  # Unrelated packets must never be opened.
    frame = pd.DataFrame(images).sample(frac=1, random_state=2)
    return (jobs[::-1], {'sample': scope}, frame, tmp_path / 'tables'), paths


def test_complete_sealed_replay_and_reduction(packets, synthetic_maps):
    args, _ = packets
    report = bc.gather(*args)
    json.dumps(report, allow_nan=False)
    assert report['packets'] == 28
    assert (report['query'], report['cal'], report['loo']) == (14, 2, 20)
    assert report['query_values'] == 84*7
    assert report['loo_identity_shifts'] == 20 and report['loo_identity_values'] == 60
    assert report['shift_draws'] == 8*18 + 4*2 + 16*14
    assert report['ring_repeats'] == report['shift_draws']+20
    assert report['finder_repeats'] == 2*(14+2+20)
    out = args[-1]
    assert set(p.name for p in out.iterdir()) == set(bc.COMPACT)
    dist, find, loo = (pd.read_csv(out / f) for f in bc.COMPACT)
    for table in (dist, find, loo):
        assert not {'uid', 'group', 'score', 'task', 'map_sha256'} & set(table)
        assert not table.to_csv(index=False).count('item-group-')
    data = synthetic_maps[1]
    row = dist.query("category == 'sample' and k == 16 and subset == 'loo' and distance == 'Z'").iloc[0]
    draws = [data[f'K16permT{s:02d}', True][1]['shifts'][f'{s:02d}'] for s in range(1, 15)]
    assert row.images == row.groups == 16 and row.n_shifts == 16*14
    assert row.n_pairs == row.n_win + row.n_tie + row.n_loss == 16*14*15*30
    assert row.n_win == 16*sum(r['Z']['win'] for r in draws)
    assert row.n_changed == 16*sum(r['changed'] for r in draws)
    assert row.half_win == pytest.approx((row.n_win + .5*row.n_tie)/row.n_pairs)
    small = dist.query("category == 'sample' and k == 4 and subset == 'loo'")
    assert small.status.eq('counts-only').all() and small.half_win.isna().all()
    assert small.n_shifts.eq(8).all() and small.n_pairs.eq(8*3*30).all()
    q = find.query("category == 'sample' and k == 4 and subset == 'query'").iloc[0]
    assert q.images == 7 and q.groups == 6 and q.n_pairs == 7*4*30
    observed = data['K4findTReadT', False][1]['ring_F_vs_Rand_changed']
    assert q.n_F_vs_Rand_changed == 7*observed
    assert q.F_vs_Rand_changed_rate == pytest.approx(observed/(4*30))
    p = loo.query("category == 'sample' and k == 16 and subset == 'loo' and finder == 'Perm' and reader == 'F'").iloc[0]
    target = sum(data[f'K16permT{i:02d}', True][0][f'K16permF{i:02d}']['top'] for i in range(1, 15))/14
    assert p.n_values == 16*14 and p.mean_top == pytest.approx(target + 7.5)


def test_per_shift_normalization_zero_denominator_and_hierarchical_means():
    def draw(win, loss):
        return dict(pairs=10, changed=win+loss,
                    **{f: dict(win=win, loss=loss, tie=10-win-loss) for f in pm.DISTANCES})
    row = next(bc._distances([draw(1, 0), draw(0, 9)]))
    assert row['changed_half_win'] == .5 and row['half_win'] == pytest.approx(.3)
    values = [('a', 'x', 1, 1), ('a', 'x', 1, 1), ('a', 'x', 2, 0), ('a', 'y', 3, 1),
              ('b', 'z', 4, 0), ('b', 'z', 5, 0)]
    rows = [dict(arm='H', k=16, subset='query', db=db, category=cat, group=g, n_pairs=10,
                 n_zero_changed=int(g == 2), half_win=v, changed_half_win=v) for db, cat, g, v in values]
    overall = bc._table(rows, []).query("db == 'equal-db'").iloc[0]
    assert overall.n_pairs == 60 and overall.groups == 5
    assert overall.half_win == .375 and pd.isna(overall.changed_half_win)


@pytest.mark.parametrize('problem,op,error', [
    ('identity', 'K16permT15', 'unchanged coordinates'),
    ('train', 'K4ctxRingT', 'training order'),
    ('finder', 'K4findFReadT', 'repeated finder'),
    ('perm', 'K4permT01', 'repeated permutation'),
    ('count', 'K4permT01', 'invalid distance'),
    ('score', 'K4ctxSameT', 'seal/score mismatch'),
    ('missing', 'K4ctxRingT', 'missing packet'),
    ('duplicate', 'K4ctxSameT', 'duplicate packet'),
    ('unsealed', 'K4ctxSameT', 'fingerprint changed'),
])
def test_rejects_broken_inputs_before_publication(packets, problem, op, error):
    args, paths = packets
    jobs, _, frame, out = args
    path = paths[op]
    if problem == 'score':
        frame.loc[frame.method.eq(op), 'score'] += 1
    elif problem in ('missing', 'duplicate'):
        job = next(j for j in jobs if j['op'] == op)
        jobs.remove(job) if problem == 'missing' else jobs.append(job)
    else:
        heldout = read(path / 'heldout.json')
        first = heldout[0]
        if problem == 'identity':
            first['values']['K16permRand15']['top'] += 1
        elif problem == 'train':
            first['train'].reverse()
        elif problem in ('finder', 'perm'):
            first['diagnostics']['ring_valid_cells'] += 1
        else:
            first['diagnostics']['shifts'] = {} if problem == 'unsealed' else first['diagnostics']['shifts']
            first['diagnostics']['shifts'].setdefault('01', {}).setdefault('TR', {})['win'] = 99999
        write(path / 'heldout.json', heldout)
        if problem != 'unsealed':
            reseal(path)
    with pytest.raises(ValueError, match=error):
        bc.gather(*args)
    assert not out.exists()
