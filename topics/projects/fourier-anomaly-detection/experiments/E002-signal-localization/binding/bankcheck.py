"""Descriptive H diagnostics from sealed P2b quality packets. No selection or inference.

One observation is an image at fixed arm and K. Subsets overlap and are never pooled.
query covers all development images. tiny and normal are query subsets. cal is the
independent calibration set. loo excludes the held reference before search. loo_first4
restricts targets to the nested prefix but still uses K-1 references. Normalize each
shift before averaging it within image. Then average images, groups, classes and
databases at their respective levels. n_* columns are sums, not macro estimates.
"""
from __future__ import annotations

from collections import Counter
import math

import pandas as pd

from explore.diagnostics import WINDOW, _check, _geometry, _rollup
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ARMS, digest, read, sha
from signalops.windows import AREAS
from . import permutation as pm, spectralring as sr
from .catalog import K, METHODS, PACKS, READERS


COMPACT = ['bank_distance.csv', 'bank_finders.csv', 'bank_loo.csv']
OPS = {k: [m for m in PACKS if METHODS[m]['k'] == k and (m in pm.SPECS or m in sr.SPECS)]
       for k in K}
NAMES = set(pm.SPECS) | set(sr.SPECS)


def _packet(job, scope, shared, seals):
    path = active(job)
    req, rows = sealed_predictions(path)
    seal = read(path / 'seal.json')
    op, cat, arm = (job[x] for x in ('op', 'cat', 'arm'))
    k = METHODS[op]['k']
    _check(job['kind'] == 'quality' and digest(['quality', req]) == job['task']
           and req['op'] == op and req['arm'] == arm
           and PACKS[op] == job['methods'] == req['methods'] == seal['methods'],
           f'wrong job or methods {cat}/{arm}/{op}')
    _check({'pred.jsonl', 'heldout.json', 'grid.z'} <= seal['files'].keys()
           and all(seal[x] == len(req[x]) for x in ('queries', 'support')), 'incomplete seal')
    seals.append((job['task'], digest(seal)))
    refs = scope['bank'][:k]
    _check(req['native'] == [scope['width'], scope['height']] and len(refs) == k
           and seal['reference']['uids'] == refs, 'wrong dimensions or bank')
    for key, ids in [('support', scope['cal']), ('queries', scope['queries']), ('reference', refs)]:
        _check([v['uid'] for v in req[key]] == ids, f'wrong {key} roster or order')
        for item in req[key]:
            u = item['uid']
            _check(shared.setdefault(('source', u), item['rgb']) == item['rgb']
                   and shared.setdefault((arm, u), item) == item, 'inconsistent input pixels')
    _check(shared.setdefault('protocol', req['protocol']) == req['protocol']
           and shared.setdefault((cat, arm, 'size'), req['size']) == req['size'],
           'inconsistent protocol or effective size')
    folds = read(path / 'heldout.json')
    _check([f['uid'] for f in folds] == refs, 'wrong held targets')
    for i, f in enumerate(folds):
        _check(f['train'] == refs[:i] + refs[i+1:], 'wrong leave-one-out training order')
    return rows + folds


def _panels(jobs, scope, images, shared, seals):
    """Require complete, unique coverage of the supplied development roster and every arm."""
    roster = [u for s in scope.values() for key in ('queries', 'cal', 'bank') for u in s[key]]
    _check(len(set(roster)) == len(roster) and all(len(s['bank']) == max(K) for s in scope.values()),
           'overlap or incomplete bank')
    tasks = {}
    for job in jobs:
        if job['op'] in NAMES:
            key = (job['cat'], job['arm'], job['op'])
            _check(key not in tasks, 'duplicate packet')
            tasks[key] = job
    expected = {(c, a) for c in scope for a in ARMS}
    fields = ['category', 'db', 'arm', 'uid', 'group', 'kind', 'method', 'ref', 'area', 'hot',
              'score', 'empty', *WINDOW]
    frame = images.loc[images.method.isin(NAMES), fields]
    _check(len(frame) and frame.area.eq(10).all() and frame.hot.eq(1).all()
           and not frame.duplicated(['arm', 'uid', 'method']).any(), 'duplicate or wrong scored panel')
    meta = frame[['uid', 'group', 'kind']].drop_duplicates()
    _check(meta.uid.is_unique and meta.group.notna().all()
           and meta.kind.isin(['tiny', 'normal', 'other']).all(), 'ambiguous group or kind')
    by_uid = meta.set_index('uid').to_dict('index')
    for (cat, arm), rows in frame.groupby(['category', 'arm'], observed=True):
        _check((cat, arm) in expected and rows.db.eq(scope[cat]['db']).all(), 'wrong category or database')
        expected.remove((cat, arm))
        scored = {(r.uid, r.method): r for r in rows.itertuples(index=False)}
        for k in K:
            data = {}
            for op in OPS[k]:
                job = tasks.pop((cat, arm, op), None)
                _check(job is not None, f'missing packet {cat}/{arm}/{op}')
                data[op] = _packet(job, scope[cat], shared, seals)
            label = dict(arm=arm, k=k, db=scope[cat]['db'], category=cat)
            i = 0
            for role, ids in [('cal', scope[cat]['cal']), ('query', scope[cat]['queries']),
                              ('loo', scope[cat]['bank'][:k])]:
                for rank, uid in enumerate(ids):
                    subsets, group = [role], uid
                    if role == 'query':
                        _check(uid in by_uid, 'missing scored image')
                        group, kind = by_uid[uid]['group'], by_uid[uid]['kind']
                        if kind in ('tiny', 'normal'):
                            subsets.append(kind)
                    elif role == 'loo' and rank < 4:
                        subsets.append('loo_first4')
                    diags, values = _join(data, i, role, uid, scored, k)
                    yield dict(**label, group=group), subsets, diags, values, shared[cat, arm, 'size']
                    i += 1
        _check(not scored, 'unmatched scored rows')
    _check(not expected and not tasks, 'incomplete panels or unexpected packets')


def _join(data, i, role, uid, scored, k):
    """Recover comparable signatures. Only held-out means and top responses are summarized."""
    diags, values = {}, {}
    for op, rows in data.items():
        row = rows[i]
        diags[op] = (row if role == 'loo' else row['meta'])['diagnostics']
        payload = row[{'loo': 'values', 'cal': 'scores', 'query': 'methods'}[role]]
        _check(row['uid'] == uid and payload.keys() == set(PACKS[op]), 'wrong payload')
        for name, value in payload.items():
            if role == 'query':
                x = scored.pop((uid, name), None)
                _check(x is not None and x.ref == f'K{k}' and x.score == value['score']
                       and x.empty == value['empty'] and len(bytes.fromhex(value['map_sha256'])) == 32
                       and [tuple(w[:2]) for w in value['windows']] == list(AREAS)
                       and value['windows'][0][2:] == [getattr(x, key) for key in WINDOW],
                       f'seal/score mismatch {name}')
                values[name] = (value['map_sha256'], value['score'], value['windows'], value['empty'])
            else:
                pair = (value['mean'], value['top']) if role == 'loo' else (value,)
                _check(all(math.isfinite(v) and v >= 0 for v in pair), 'invalid normal response')
                values[name] = pair
    return diags, values


def _positions(d, pairs, valid):
    """Store each finder once, regardless of how many center readers were run."""
    result = dict(n_windows=d['windows'], n_empty_windows=d['ring_empty_windows'],
                  n_valid_cells=d['ring_valid_cells'], n_pairs=pairs)
    for f in sr.FIND:
        moved, diagonal, dx, dy = (d[f'ring_{f}_{t}'] for t in ('nonzero', 'diagonal', 'dx', 'dy'))
        _check(0 <= diagonal <= moved <= valid and max(abs(dx), abs(dy)) <= moved
               and abs(dx)+abs(dy) <= moved+diagonal and (moved+diagonal-dx-dy) % 2 == 0,
               'impossible displacement counts')
        for key, value in [('nonzero', moved), ('diagonal', diagonal), ('dx', dx), ('dy', dy)]:
            result[f'n_{f}_{key}'] = value
            suffix = 'mean' if key in ('dx', 'dy') else 'rate'
            result[f'{f}_{key}_{suffix}'] = value / pairs
    for a, b in sr.DIAG_PAIRS:
        key = f'{a}_vs_{b}_changed'
        diff = d['ring_' + key]
        ma, mb = (d[f'ring_{f}_nonzero'] for f in (a, b))
        _check(abs(ma-mb) <= diff <= min(valid, ma+mb)
               and abs(d[f'ring_{a}_diagonal'] - d[f'ring_{b}_diagonal']) <= diff
               and all(abs(d[f'ring_{a}_{axis}']-d[f'ring_{b}_{axis}']) <= 2*diff
                       for axis in ('dy', 'dx')), 'impossible finder difference')
        result['n_' + key] = diff
        result[key + '_rate'] = diff / pairs
    return result


def _audit(diags, values, size, k, held, counts):
    ny, nx, empty, cells = _geometry(*size)
    n, windows = k-int(held), ny*nx
    pairs, valid = n*windows, n*(windows-empty)
    common = dict(nominal_k=k, references=n, windows=windows)
    prefix = f'K{k}'
    same, ring = (diags[prefix + 'ctx' + mode + 'T'] for mode in ('Same', 'Ring'))
    _check(same == dict(**common, shifts={}), 'wrong Same diagnostics')
    searches = [d for m, d in diags.items() if m in sr.SPECS]
    d = searches[0]
    _check(len(searches) == 3 and all(x == d for x in searches)
           and all(type(x) is int for x in d.values()), 'repeated finder diagnostics disagree')
    counts['finder_repeats'] += len(searches)-1
    common.update(ring_empty_windows=empty, ring_valid_cells=cells, ring_pairs=pairs)
    _check(all(d[key] == v for key, v in common.items()), 'wrong search geometry')
    positions = _positions(d, pairs, valid)
    common['ring_nonzero'] = d['ring_RGBSD_nonzero']
    _check(ring == dict(**common, shifts={}), 'RGBSD/Ring diagnostics disagree')

    def equal(first, second):
        for v in READERS:
            _check(values[first(v)] == values[second(v)], 'unchanged coordinates changed response')

    def reader(f):
        return lambda v: prefix + ('ctxRing' + v if f == 'RGBSD' else f'find{f}Read{v}')

    for a, b in sr.DIAG_PAIRS:
        if not d[f'ring_{a}_vs_{b}_changed']:
            equal(reader(a), reader(b))
    draws = []
    for s in range(1, k):
        p = diags[f'{prefix}permT{s:02d}']
        _check(p.keys() == ring.keys() and all(p[key] == v for key, v in common.items())
               and set(p['shifts']) == {f'{s:02d}'}, 'repeated permutation diagnostics disagree')
        counts['ring_repeats'] += 1
        r = p['shifts'][f'{s:02d}']
        changed = r['changed']
        _check((r['shift'], r['effective_shift'], r['pairs']) == (s, s % n, pairs)
               and type(changed) is int and 0 <= changed <= min(valid, 2*common['ring_nonzero'])
               and (s % n or not changed), 'invalid shift or changed count')
        for key in pm.DISTANCES:
            w, t, l = (r[key][v] for v in ('win', 'tie', 'loss'))
            _check(all(type(v) is int and v >= 0 for v in (w, t, l))
                   and w+t+l == pairs and w+l <= changed, 'invalid distance counts')
        if not changed:
            equal(reader('RGBSD'), lambda v: f'{prefix}perm{v}{s:02d}')
        if s % n:
            draws.append(r)
        else:
            counts['loo_identity_shifts'] += 1
            counts['loo_identity_values'] += len(READERS)
    # A cyclic shift and its inverse disagree at the same number of coordinates.
    changed = [r['changed'] for r in draws]
    _check(len(draws) == n-1 and changed == changed[::-1] and sum(changed) % 2 == 0,
           'incomplete or inconsistent rotation orbit')
    counts['shift_draws'] += len(draws)
    return positions, draws


def _distances(draws):
    n = len(draws)
    base = dict(n_shifts=n, n_pairs=sum(r['pairs'] for r in draws),
                n_changed=sum(r['changed'] for r in draws),
                n_zero_changed=sum(r['changed'] == 0 for r in draws),
                changed_rate=math.fsum(r['changed']/r['pairs'] for r in draws)/n)
    for key in pm.DISTANCES:
        row = dict(base, distance=key)
        for name in ('win', 'tie', 'loss'):
            row['n_'+name] = sum(r[key][name] for r in draws)
            row[name+'_rate'] = math.fsum(r[key][name]/r['pairs'] for r in draws)/n
        row['half_win'] = row['win_rate'] + .5*row['tie_rate']
        row['changed_half_win'] = float('nan') if base['n_zero_changed'] else .5 + math.fsum(
            (r[key]['win']-r[key]['loss']) / (2*r['changed']) for r in draws)/n
        yield row


def _loo(values, k):
    for v in READERS:
        groups = {'Same': [f'K{k}ctxSame{v}'], 'RGBSD': [f'K{k}ctxRing{v}'],
                  'Perm': [f'K{k}perm{v}{s:02d}' for s in range(1, k-1)]}
        groups.update({f: [f'K{k}find{f}Read{v}'] for f in READERS})
        for finder, names in groups.items():
            mean, top = (math.fsum(values[m][i] for m in names) / len(names) for i in (0, 1))
            yield dict(finder=finder, reader=v, n_values=len(names), mean_response=mean, mean_top=top)


def _table(rows, keys):
    table = _rollup(rows, extra=['k', *keys])
    if 'n_zero_changed' in table:
        table.loc[table.n_zero_changed.gt(0), 'changed_half_win'] = float('nan')
    fields = [c for c in rows[0] if c not in ['arm', 'k', 'db', 'category', 'group', 'subset', *keys]
              and not c.startswith('n_')]
    few = table.groups.lt(5)
    table.loc[few, fields] = float('nan')
    table['status'] = few.map({True: 'counts-only', False: 'descriptive'})
    return table


def gather(jobs, scope, images, out):
    """Verify the complete roster and all replays before writing aggregate-only CSVs."""
    counts, shared, seals = Counter(), {}, []
    dist, finders, loo = [], [], []
    for label, subsets, diags, values, size in _panels(jobs, scope, images, shared, seals):
        role = subsets[0]
        counts[role] += 1
        counts[role+'_values'] += len(values)
        positions, draws = _audit(diags, values, size, label['k'], role == 'loo', counts)
        distances = list(_distances(draws))
        held = list(_loo(values, label['k'])) if role == 'loo' else []
        for subset in subsets:
            info = dict(**label, subset=subset)
            dist.extend(dict(**info, **r) for r in distances)
            finders.append(dict(**info, **positions))
            loo.extend(dict(**info, **r) for r in held)
    _check(counts['loo_identity_shifts'] == counts['loo'], 'missing identity replay')
    tables = [_table(dist, ['distance']), _table(finders, []), _table(loo, ['finder', 'reader'])]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in zip(COMPACT, tables, strict=True):
        table.to_csv(out / name, index=False, float_format='%.12g')
    return dict(version='bankcheck_v1', source=sha(__file__), protocol=shared['protocol'],
                packets=len(seals), seals=digest(sorted(seals)), **counts,
                tables={name: len(table) for name, table in zip(COMPACT, tables, strict=True)})
