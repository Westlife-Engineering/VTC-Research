"""Post-seal P2b joins on gpu39. Run with python -B -m redistribution.score."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from expansion import score as base
from signalops import audit, statistics as st
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from .catalog import METHODS, PACKS
from .pixel import VERSION

LABEL = {'normal': 'normal', 'tiny': 'tiny', 'other_anomaly': 'other'}


def packet(job, cert):
    """Rebind the active attempt to the accepted manifest before reading either endpoint."""
    path = active(job)
    proof = read(checked(path.parent/'accepted.json', cert['tasks'][job['task']]))
    assert proof == read(path/'done.json') and proof['task'] == job['task']
    for filename in ('pixel.json', 'seal.json', 'request.json'):
        checked(path/filename, proof['files'][filename])
    req, rows = sealed_predictions(path)
    assert job['kind'] == 'quality' and digest(['quality', req]) == job['task']
    assert req['protocol'] == cert['protocol'] and req['arm'] == job['arm']
    assert req['methods'] == job['methods'] == PACKS[job['op']] and req['op'] == job['op']
    return path, req, rows


def check_ranking(ranking, methods, expected):
    """Recompute rates using Python integers. Expected rows follow query and component order."""
    assert ranking['version'] == VERSION and set(ranking['methods']) == set(methods)
    assert ranking['regions'] == len(expected)
    assert ranking['images'] == len({u for u, *_ in expected})
    for name in methods:
        background_stats = {}
        for row, identity in zip(ranking['methods'][name], expected, strict=True):
            uid, _, p, b = identity
            assert tuple(row[k] for k in ('uid', 'component', 'pixels', 'background')) == identity
            w, e, g, d, above, equal = (row[k] for k in
                ('wins', 'ties', 'bg_above', 'bg_equal', 'above', 'equal'))
            assert all(type(x) is int for x in (w, e, g, d, above, equal))
            assert 0 <= w <= w+e <= p*b and 0 <= above <= above+equal <= p
            assert 0 <= g < g+d <= b and 0 < b-100*g <= 100*d
            cutoff = row['bg_threshold']
            assert math.isfinite(cutoff) and cutoff >= 0
            assert background_stats.setdefault(uid, (cutoff, g, d)) == (cutoff, g, d)
            assert row['win'] == w/(p*b) and row['tie'] == e/(p*b)
            assert row['auc'] == (2*w+e)/(2*p*b)
            assert row['top01'] == (100*above*d + equal*(b-100*g))/(100*p*d)


@contextmanager
def development_rows(rows):
    # Only the isolated CPU category process accesses these two historical lookup functions.
    # In particular, do not call the gpu41 identity resolver or its cached audit lookup.
    previous = base.identities, audit.source_ids
    try:
        base.identities = audit.source_ids = lambda: rows
        yield
    finally:
        base.identities, audit.source_ids = previous


def category(args):
    from .prepare import identities

    cat, cfg, jobs, cuts, tmp, cert = args
    rows = identities()
    with development_rows(rows):
        names = base.score_category((cat, cfg, jobs, cuts, tmp, list(METHODS)))
    roi = pd.read_pickle(tmp/f'{cat}-roi.pkl')
    tiny = [u for u in cfg['queries'] if rows[u]['tiny']]
    size = cfg['width'] * cfg['height']
    expected = [(r.uid, int(r.component), int(r.pixels), size-rows[r.uid]['mask_pixels'])
                for r in roi[roi.uid.isin(tiny)].itertuples()]
    assert list(dict.fromkeys(u for u, *_ in expected)) == tiny
    ranked = []
    for j in jobs:
        path, req, _ = packet(j, cert)
        for field, key in (('support', 'cal'), ('queries', 'queries'), ('reference', 'bank')):
            ids = cfg[key] if key != 'bank' else cfg[key][:METHODS[j['op']]['k']]
            assert [i['uid'] for i in req[field]] == ids
        result = read(path/'pixel.json')
        assert result['seal'] == sha(path/'seal.json')
        assert result['n'] == len(cfg['queries']) and result['pixels'] == size*result['n']
        assert result['positive'] == sum(rows[u]['mask_pixels'] for u in cfg['queries'])
        assert set(result['ap']) == set(j['methods']) and all(0 <= x <= 1 for x in result['ap'].values())
        ranking = result['ranking']
        check_ranking(ranking, j['methods'], expected)
        for m, data in ranking['methods'].items():
            ranked.extend(dict(arm=j['arm'], method=m, **r) for r in data)
    pd.DataFrame(ranked).to_pickle(tmp/f'{cat}-ranking.pkl')
    return [n for n in names if n != 'exposure'] + ['ranking']


def check_roster(roster, scope):
    assert roster.uid.is_unique and set(roster.uid) == {u for s in scope.values() for u in s['queries']}
    assert len(roster) == 926 and roster.group.nunique() == 471
    assert roster.kind.value_counts().to_dict() == dict(tiny=388, normal=359, other=179)
    assert set(roster.stratum) == set(LABEL)
    roster['stratum'] = roster.stratum.map(LABEL)
    assert roster.loc[roster.stratum.eq('other'), 'group'].nunique() == 40
    assert int(roster.stratum.eq('other').sum()) == 179
    tiny = roster[roster.kind.eq('tiny')]
    assert tiny.group.nunique() == 212 and tiny.regions.sum() == 784


def join(scope, jobs, cert, stage, out, tmp):
    cuts = read(checked(stage/'thresholds.json', cert['thresholds']))
    assert len(jobs) == len(cert['tasks']) == len(scope)*len(ARMS)*len(PACKS)
    assert set(cert['tasks']) == {j['task'] for j in jobs}
    assert {(j['cat'], j['arm'], j['op']) for j in jobs} == {
        (cat, a, op) for cat in scope for a in ARMS for op in PACKS}
    roster_ids = [u for cfg in scope.values() for key in ('queries', 'cal', 'bank') for u in cfg[key]]
    assert len(scope) == 7 and len(set(roster_ids)) == len(roster_ids) == 1272
    assert all(len(s['bank']) == 16 and len(s['cal']) >= 19 for s in scope.values())
    work = [(c, cfg, [j for j in jobs if j['cat'] == c], cuts[c], tmp, cert)
            for c, cfg in scope.items()]
    with ProcessPoolExecutor(max_workers=len(scope)) as executor:
        names = list(executor.map(category, work))
    assert all(group == names[0] for group in names)
    files = {}
    panels = (len(METHODS) + len(base.GEOMETRY))*len(ARMS)*3
    for name in names[0]:
        table = pd.concat([pd.read_pickle(tmp/f'{cat}-{name}.pkl') for cat in scope], ignore_index=True)
        if name == 'roster':
            check_roster(table, scope)
            roster = table
        elif name == 'images':
            table = table.merge(roster, on='uid', validate='many_to_one')
            assert len(table) == len(roster)*panels and not table.duplicated(['uid', *base.KEYS]).any()
            assert table.coverage.isna().equals(table.kind.eq('normal'))
            assert set(table.method) == set(METHODS) | set(base.GEOMETRY)
            actual = table[table.method.isin(METHODS)]
            assert actual.threshold.notna().all() and np.array_equal(actual.opened, actual.score > actual.threshold)
        elif name == 'regions':
            assert len(table) == roster.regions.sum()*panels and table.ratio.between(0, 1).all()
            assert not table.duplicated(['uid', 'component', *base.KEYS]).any()
        elif name == 'ranking':
            assert len(table) == 784*len(ARMS)*len(METHODS)
            assert not table.duplicated(['uid', 'component', 'arm', 'method']).any()
        elif name in ('thresholds', 'pixel'):
            assert len(table) == 7*len(ARMS)*len(METHODS)
            assert not table.duplicated(['category', 'arm', 'method']).any()
        if name in ('images', 'regions', 'random', 'ranking'):
            path = out/(name+'.pkl')
            table.to_pickle(path)
        else:
            path = out/(name+'.csv')
            table.to_csv(path, index=False)
        files[path.name] = sha(path)
    verified = st.load_roster(out/'roster.csv')
    return dict(files=files, n=len(verified), groups=int(verified.group.nunique()), tiny=388,
                regions=int(verified.regions.sum()), tiny_regions=784, strata=LABEL, ranking=VERSION)


def main():
    from .runner import STUDY, inputs, plans, require, snapshot

    start = t0()
    assert __debug__ and not (ROOT/'stages/P3').exists()
    with (ROOT/'score.lock').open('a') as lock, TemporaryDirectory(dir=STUDY) as directory:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (STUDY/'scored').exists()
        cert = require('quality')
        source = snapshot(new_id())
        out = Path(directory)/'scored'
        out.mkdir()
        result = join(inputs()[0], plans('quality'), cert, STUDY, out, Path(directory))
        write(out/'score.json', dict(**result, execution=elapsed(start), cmd=sys.argv,
              quality=sha(STUDY/'quality-accepted.json'), protocol=cert['protocol'], source=source))
        out.rename(STUDY/'scored')
        print('verified', result['n'], 'development queries,', result['tiny_regions'], 'tiny components', flush=True)


if __name__ == '__main__':
    main()
