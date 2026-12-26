"""K16x training holdouts and descriptive audits of the same diagnostics on P2b.

Use run_holdout only in an initialized RGB worker. Each diagnostic is attached to
one image. Matching counts appear once across both packs. The tables sum raw n_*
columns and average rates within scene, then class, database and across databases.
Only defined within-image correlations contribute to z_match_corr. The response
mean and top 0.1% in the LOO table are measured after filling, unlike top_* in
the residual table (fractional top 1% of pre-fill windows, including ties).
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from signalops.provenance import ARMS, ROOT, checked, digest, elapsed, read, sha, t0, write
from .crossing import K, PACKS, SPECS

COMPACT = ('crossing_support.csv', 'crossing_residuals.csv', 'crossing_loo.csv')
WINDOW_COUNTS = ('zero_query_windows', 'low_query_windows', 'bracketed_windows')
PAIR_COUNTS = ('exact_matches', 'tied_matches', 'distinct_matches', 'low_reference_pairs')
MATCH = ('match_mean', 'match_median', 'match_p95', 'match_max')
COMMON = ('nominal_k', 'references', 'position', 'windows', 'matches',
          *WINDOW_COUNTS, *PAIR_COUNTS, *MATCH)
SIGNAL = ('q_mean', 'null_mean', 'z_mean', 'z_abs_mean', 'positive_windows',
          'z_match_corr', 'top_match_mean', 'top_bracketed_fraction', 'top_z_mean')


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _request(req):
    names = req['methods']
    refs = [r['uid'] for r in req['reference']]
    ids = refs + [x['uid'] for x in req['support'] + req['queries']]
    _check(PACKS.get(req['op']) == names and req['arm'] in ARMS, 'wrong crossing packet')
    _check(len(refs) == K and len(set(ids)) == len(ids), 'overlap or incomplete bank')
    _check(len(req['size']) == 2 and min(req['size']) > 0, 'invalid geometry')
    return refs


def run_holdout(path, req):
    """Same per-image features, search, scores and fold order as the quality pass."""
    import torch
    from .worker import configured

    _request(req)
    path = Path(path)
    _check(not req['queries'] and not req['support'] and read(path/'request.json') == req,
           'expected a sealed reference-only request')
    _check(not any((path/name).exists() for name in ('heldout.json', 'seal.json')),
           'holdout already attempted')
    start = t0()
    with torch.no_grad(), configured() as worker:
        model, info, folds = worker.reference(req, req['methods'], diagnostic=True)
        del model
    write(path/'heldout.json', folds)
    seal = dict(request=digest(req), reference=info, methods=req['methods'], queries=0, support=0,
                files={'heldout.json': sha(path/'heldout.json')}, time=elapsed(start),
                peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(path/'seal.json', seal)
    return seal


def _diagnostics(d, names, size, held):
    n = math.prod(len(range(0, max(1, v-8), 8)) for v in size)
    k = K - int(held)
    fields = set(COMMON) | {m+'_'+key for m in names for key in SIGNAL}
    _check(d.keys() == fields and (d['nominal_k'], d['references'], d['position'],
           d['windows'], d['matches']) == (K, k, 'GlobalTD', n, n*k), 'crossing grid or fields')
    for keys, bound in ((WINDOW_COUNTS, n), (PAIR_COUNTS, n*k)):
        _check(all(type(d[f]) is int and 0 <= d[f] <= bound for f in keys), 'support counts')
    _check(d['distinct_matches'] >= k and d['zero_query_windows'] <= d['low_query_windows']
           and 0 <= d['match_median'] <= d['match_p95'] <= d['match_max']
           and 0 <= d['match_mean'] <= d['match_max'] * (1 + 1e-12)
           and math.isfinite(d['match_max']), 'invalid search summary')
    for m in names:
        q, b, z, absolute, pos, corr, dist, covered, top = (d[m+'_'+f] for f in SIGNAL)
        _check(all(math.isfinite(x) for x in (q,b,z,absolute,dist,covered,top))
               and min(q,b,absolute,dist) >= 0 and 0 <= covered <= 1
               and type(pos) is int and 0 <= pos <= n
               and (corr is None or -1 <= corr <= 1), 'invalid residual diagnostics')
        # The subtraction is FP32 per window. Recomputing it after the means is FP64.
        _check(abs((q-b)-z) <= 2e-7*(q+b) + 1e-43 and abs(z) <= absolute*(1+1e-12)
               and dist <= d['match_max']*(1+1e-12), 'inconsistent signed residual or distance')
        if pos == 0:
            _check(math.isclose(top, z, rel_tol=1e-12, abs_tol=1e-43)
                   and math.isclose(dist, d['match_mean'], rel_tol=1e-12)
                   and math.isclose(covered, d['bracketed_windows']/n, rel_tol=1e-12),
                   'constant positive part must distribute top mass uniformly')
    if 'K16xCross' in names:
        _check(d['K16xCross_q_mean'] == d['K16xUncentered_q_mean']
               and d['K16xUncentered_null_mean'] == 0, 'uncentered control mismatch')


def audit_packet(path):
    """Validate either an independent holdout or a sealed quality packet. No GT access."""
    path = Path(path)
    req, seal = read(path/'request.json'), read(path/'seal.json')
    refs, names = _request(req), req['methods']
    _check(seal['request'] == digest(req) and seal['reference']['uids'] == refs
           and seal['methods'] == names and all(seal[f] == len(req[f]) for f in ('support','queries')),
           'wrong seal, roster or counts')
    keys = req['support'] + req['queries']
    files = seal['files']
    _check(set(files) == {'heldout.json', 'pred.jsonl', 'grid.z', 'matches.z'}
           or (not keys and set(files) == {'heldout.json'}), 'incomplete packet')
    for f, fp in files.items():
        checked(path/f, fp)
    folds = read(path/'heldout.json')
    _check([x['uid'] for x in folds] == refs, 'holdout order')
    for i, fold in enumerate(folds):
        _check(fold['train'] == refs[:i] + refs[i+1:], 'leave-one-out training order')
        _check(fold['values'].keys() == set(names) and all(
            math.isfinite(v[key]) and v[key] >= 0
            for v in fold['values'].values() for key in ('mean', 'top')), 'invalid held-out response')
        _diagnostics(fold['diagnostics'], names, req['size'], True)
    rows = []
    if 'pred.jsonl' in files:
        with (path/'pred.jsonl').open() as source:
            rows = [json.loads(line) for line in source]
    for i, (row, key) in enumerate(zip(rows, keys, strict=True)):
        payload = 'scores' if i < len(req['support']) else 'methods'
        _check(not row['failed'] and row['uid'] == key['uid'] and row['effective'] == key['effective']
               and row[payload].keys() == set(names), 'prediction alignment')
        _diagnostics(row['meta']['diagnostics'], names, req['size'], False)
    return req, rows, folds


def _append(tables, label, diagnostics, values):
    support, residuals, loo = tables
    common = [{key:d[key] for key in COMMON} for d in diagnostics]
    _check(len(common) == 2 and common[0] == common[1], 'matching differs between packets')
    d = common[0]
    n, pairs = d['windows'], d['matches']
    row = dict(n_windows=n, n_matches=pairs, **{key:d[key] for key in MATCH})
    for keys, denom in ((WINDOW_COUNTS, n), (PAIR_COUNTS, pairs)):
        for key in keys:
            row['n_'+key] = d[key]
            row[key+'_fraction'] = d[key]/denom
    support.append(dict(**label, **row))
    for names, diag in zip(PACKS.values(), diagnostics, strict=True):
        for m in names:
            r = {f:diag[m+'_'+f] for f in SIGNAL}
            pos = r.pop('positive_windows')
            valid = r['z_match_corr'] is not None
            if not valid:
                r['z_match_corr'] = float('nan')
            residuals.append(dict(**label, method=m, **r, n_windows=n, n_positive_windows=pos,
                                  n_valid_corr=int(valid), positive_fraction=pos/n,
                                  n_positive_mean=int(r['z_mean'] > 0),
                                  delta_top_match=r['top_match_mean'] - d['match_mean'],
                                  delta_top_bracketed=r['top_bracketed_fraction'] - d['bracketed_windows']/n))
            if values:
                value = values[m]
                loo.append(dict(**label, method=m, mean_response=value['mean'], mean_top=value['top']))


def _summarize(packets, out, scope, scored=None, tasks=None):
    from explore.diagnostics import _rollup

    holdout = scored is None
    expected = {(a,c,o) for a in ARMS for c in scope for o in PACKS}
    _check(expected and packets.keys() == expected, 'missing or excess crossing packets')
    roles = ('bank',) if holdout else ('bank','cal','queries')
    roster = [u for s in scope.values() for role in roles for u in s[role]]
    _check(len(set(roster)) == len(roster), 'overlapping roster')
    tables = ([], [], [])
    counts, seals, heldout, shared = Counter(), [], [], {}
    for cat, cfg in scope.items():
        for arm in ARMS:
            data = []
            for op in PACKS:
                key = (arm,cat,op)
                path = Path(packets[key])
                req, rows, folds = audit_packet(path)
                seals.append((key, sha(path/'seal.json')))
                heldout.append((key, sha(path/'heldout.json')))
                if tasks is not None:
                    _check(tasks[key] == digest(['quality',req]), 'wrong task digest')
                _check((arm,op) == (req['arm'],req['op'])
                       and req['native'] == [cfg['width'],cfg['height']], 'packet identity')
                _check(shared.setdefault('protocol',req['protocol']) == req['protocol']
                       and shared.setdefault((cat,arm),req['size']) == req['size'], 'protocol or size mismatch')
                for field, role in [('reference','bank'), ('support','cal'), ('queries','queries')]:
                    ids = cfg[role] if role in roles else []
                    _check([x['uid'] for x in req[field]] == ids, 'wrong role or roster')
                    for x in req[field]:
                        u = x['uid']
                        _check(shared.setdefault(u,x['rgb']) == x['rgb']
                               and shared.setdefault((arm,u),x) == x, 'input mismatch')
                data.append(folds + rows)
            for left, right in zip(*data, strict=True):
                uid = left['uid']
                values = {}
                if 'train' in left:
                    group, subsets = uid, ['loo']
                    values = {**left['values'], **right['values']}
                    diags = [x['diagnostics'] for x in (left,right)]
                else:
                    diags = [x['meta']['diagnostics'] for x in (left,right)]
                    if 'scores' in left:
                        group, subsets = uid, ['cal']
                    else:
                        for method, item in {**left['methods'], **right['methods']}.items():
                            rec = scored.pop((arm,uid,method))
                            _check((rec.category,rec.db,rec.score) == (cat,cfg['db'],item['score']),
                                   'scored identity or score mismatch')
                        group, subsets = rec.group, ['query',rec.kind]
                counts[subsets[0]] += 1
                for subset in subsets:
                    label = dict(db=cfg['db'], category=cat, arm=arm, group=group, subset=subset,
                                 references=K-int(subset == 'loo'))
                    _append(tables, label, diags, values)
    _check(not scored, 'unmatched scores')
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    files, lengths = {}, {}
    for i, (name, rows) in enumerate(zip(COMPACT, tables, strict=True)):
        result = _rollup(rows, extra=['references'] + (['method'] if i else []))
        result.to_csv(out/name, index=False, float_format='%.12g')
        files[name], lengths[name] = sha(out/name), len(result)
    return dict(version='crossing_audit_v1', source=sha(__file__), protocol=shared['protocol'],
                packets=len(seals), seals=digest(sorted(seals)), heldout=digest(sorted(heldout)),
                **counts, tables=lengths, files=files)


def holdout_summary(packets, out, scope=None):
    """packets maps (arm, category, op) to each reference-only attempt directory."""
    return _summarize(packets, out, read(ROOT/'meta/pool.json') if scope is None else scope)


def gather(jobs, scope, images, out):
    """Join only after sealing. Expect the single main area and hot-spot panel."""
    from signalops.dispatch import active

    packets, tasks = {}, {}
    for job in jobs:
        if job['op'] in PACKS:
            key = job['arm'], job['cat'], job['op']
            _check(key not in packets and job['kind'] == 'quality'
                   and job['methods'] == PACKS[job['op']], 'duplicate or wrong job')
            packets[key], tasks[key] = active(job), job['task']
    fields = ['arm', 'category', 'db', 'uid', 'group', 'kind', 'area', 'hot', 'method', 'score']
    frame = images.loc[images.method.isin(SPECS), fields]
    _check(frame.area.eq(10).all() and frame.hot.eq(1).all()
           and not frame.duplicated(['arm','uid','method']).any(), 'duplicate or wrong comparison')
    meta = frame[['uid','group','kind']].drop_duplicates()
    _check(meta.uid.is_unique and meta.group.notna().all()
           and meta.kind.isin(['tiny','normal','other']).all(), 'ambiguous image metadata')
    scored = {(x.arm,x.uid,x.method):x for x in frame.itertuples(index=False)}
    return _summarize(packets, out, scope, scored, tasks)
