"""Post-seal diagnostics for E002 §2.6. No candidate selection or scoring.

COMPACT names the portable tables. Other CSVs contain per-image or per-reference
evidence. Counts are raw counts. Numeric response and localization means first
average frames within a group, then groups within a class. Conditional contrasts
also weight classes equally in each database, then the two databases equally.
A missing database leaves the two-database estimate blank. Empty strata remain
in the tables. Quality-worker solver_ms includes all maps of one operator once.
It is neither the isolated benchmark time nor a sum over its auxiliary maps.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np
import pandas as pd

from signalops.provenance import canonical, digest, read, sha
from . import bank, modes, structures
from .catalog import OPS, permission


COMPACT = ('diag_solvers.csv', 'diag_modes.csv', 'diag_search.csv',
           'diag_conditions.csv', 'diag_loo.csv', 'diag_wiener.csv')
CLASS = ['db', 'category']
CELL = CLASS + ['arm', 'op', 'role', 'kind']
OUTCOMES = ['coverage', 'miss', 'opened']
PAIR_INFO = ('blocks', 'fitted_blocks', 'pixels', 'fitted_pixels', 'corresponding_pairs',
             'possible_pairs', 'no_fit', 'support_sha256', 'pair_sha256')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(value):
    return canonical(value).decode()


def _compact(value):
    # Large-image search counts can exceed eight digits.
    return str(int(value)) if value.is_integer() else format(value, '.8g')


def _counts(values):
    return '|'.join(f'{k}={v}' for k, v in sorted(Counter(values.dropna()).items()))


def _number(value):
    return math.isfinite(value) and value >= 0


def _check_pair(row, n, kind, size, held):
    w, h = size
    blocks = math.ceil(w/bank.BLOCK) * math.ceil(h/bank.BLOCK)
    fitted, pixels = row['fitted_blocks'], row['fitted_pixels']
    count = row['corresponding_pairs']
    _require(row['blocks'] == blocks and row['pixels'] == w*h and
             row['possible_pairs'] == blocks*math.comb(n, 2) and
             0 <= fitted <= blocks and fitted <= count <= fitted*math.comb(n, 2) and
             fitted <= pixels <= min(w*h, fitted*bank.BLOCK**2) and
             row['no_fit'] == (fitted == 0), 'inconsistent normal-pair support')
    for field in ('support_sha256', 'pair_sha256'):
        _require(len(bytes.fromhex(row[field])) == 32, f'invalid {field}')
    if kind == 'Wiener' and fitted:
        _require(0 <= row['gain_rms'] <= 1.0001, 'invalid Wiener gain')
    if held:
        for field in ('matched_rmse', 'matched_Y_rmse'):
            _require(_number(row[field]) if fitted else row[field] is None,
                     f'inconsistent {field} support')


def _validate_bank(req, info, folds):
    op = req['op']
    if op not in bank.INDEX:
        _require(not folds, 'unexpected holdouts outside K')
        return
    k, kind = bank.INDEX[op]
    uids = info['uids']
    _require(len(folds) == k and [f['uid'] for f in folds] == uids,
             f'{op} incomplete or repeated held-out UID')
    if kind in bank.PAIRS:
        _check_pair(info, k, kind, req['size'], False)
    for i, fold in enumerate(folds):
        _require(fold['train'] == uids[:i] + uids[i+1:], f'{op} held-out training set mismatch')
        for field in ('mean', 'top'):
            _require(_number(fold[field]), f'{op} invalid holdout {field}')
        if kind in (*bank.PAIRS, 'Y'):
            _require(_number(fold['rmse']), f'{op} invalid holdout RMSE')
        if kind in bank.PAIRS:
            _check_pair(fold, k-1, kind, req['size'], True)


def _read_job(j):
    # Dispatch and pixels are trusted join code. No mask or model access here.
    from signalops.dispatch import active
    from signalops.pixels import sealed_predictions

    path = active(j)
    req, preds = sealed_predictions(path)
    seal = read(path/'seal.json')
    _require(j.get('kind', 'quality') == 'quality' and digest(['quality', req]) == j['task']
             and req['arm'] == j['arm'] and req['op'] == j['op']
             and req['methods'] == j['methods'] == OPS[j['op']]['outputs'] == seal['methods'],
             f"wrong quality packet for {j['task']}")
    _require({'heldout.json', 'pred.jsonl'} <= seal['files'].keys(), 'unsealed evidence')
    info, folds = seal['reference'], read(path/'heldout.json')
    ids = [r['uid'] for r in req['reference']]
    _require(info['uids'] == ids and len(set(ids)) == len(ids) == permission(j['op'])
             and not set(ids).intersection(p['uid'] for p in preds), 'reference identity conflict')
    _validate_bank(req, info, folds)
    return req, preds, info, folds, dict(attempt=path.name, seal_sha256=sha(path/'seal.json'),
                                        heldout_sha256=seal['files']['heldout.json'])


def _mode_rows(identity, diag, methods, values):
    """Auxiliary metrics use the preassigned mode number even if extraction failed."""
    op = identity['op']
    for name in methods[1:]:
        suffix = name[len(op)+1:]
        row = dict(identity, method=name, **values[name])
        if suffix == 'residual':
            row['residual_energy_fraction'] = diag['residual_energy_fraction']
        elif suffix != 'dc':
            i = int(suffix[1:]) - 1
            if op == 'LogGabor':
                row['angle_deg'] = OPS[op]['setup']['angles_deg'][i]
                if 'noise_thresholds' in diag:
                    row['noise_threshold'] = diag['noise_thresholds'][i]
                    row['zero_direction'] = int(i+1 in diag['zero_directions'])
            elif op == 'VMD' and 'centers_xy' in diag:
                x, y = diag['centers_xy'][i]
                row.update(center_x=x, center_y=y, radius=math.hypot(x, y),
                           held_sweeps=diag['held_sweeps'][i],
                           inactive=int(i+1 in diag['inactive_modes']),
                           nearby=int(any(i+1 in pair for pair in diag['nearby_pairs'])))
            elif op == 'BEMD':
                stages = diag.get('stages', [])
                row.update(extracted=int(i < diag.get('extracted', 0)), stop='unattempted')
                if i < len(stages):
                    stage = stages[i]
                    hi, lo = stage['last_extrema']
                    row.update(stop=stage['stop'], sifts=stage['sifts'], maxima=hi, minima=lo,
                               largest_radius=stage['largest_radius'],
                               update_energy_ratio=stage['update_energy_ratio'])
        yield row


def _search(op, d):
    """Keep actual evaluations separate from null-model correction factors."""
    setup = OPS[op]['setup']
    result = dict(tests=d['tests'], state=None, null=setup.get('null', 'none'),
                  correction=setup.get('correction', 'none'))
    _require(d.get('null') == setup.get('null'), 'unexpected search null')
    if op == 'LineNFA':
        t = d['tests_by_length']
        _require(t['17'] + t['33'] == d['tests'], 'line search count')
        result.update(tests_17=t['17'], tests_33=t['33'], significant=d['significant_segments'])
    elif op == 'RegionNFA':
        levels = d['levels']
        _require([v['per_thousand'] for v in levels] == setup['per_thousand'] and
                 sum(v['components'] for v in levels) == d['tests'], 'region search count')
        result.update(root_threshold_trials=d['root_threshold_trials'],
                      log10_shape_tests_upper=d['log10_shape_tests_upper'],
                      significant=sum(v['significant'] for v in levels))
        for v in levels:
            result[f"components_{v['per_thousand']}permille"] = v['components']
    elif op == 'Graph':
        result.update(anchors=d['anchors'], blocks=d['blocks'], isolated=d['isolated'],
                      effective_degree=d['mean_effective_degree'])
    elif op == 'BlockPC':
        n, accepted, rejected = d['tests'], d['accepted'], d['fallback_blocks']
        _require(n > 0 and n == accepted + rejected and sum(d['rejected'].values()) == rejected
                 and d['failed'] == (accepted == 0), 'block acceptance accounting')
        state = 'all_rejected' if not accepted else ('partial' if rejected else 'all_accepted')
        result.update(state=state, accepted=accepted, fallback_blocks=rejected,
                      accepted_rate=accepted/n, exposed_block_pixels=d['exposed_block_pixels'],
                      adjacent_valid=d['adjacent_valid'], adjacent_equal=d['adjacent_equal'],
                      **{f'rejected_{k}': v for k, v in d['rejected'].items()})
    elif op == 'Notch':
        _require(d['failed'] == (d['fallback'] == 'Notch_base') == (not d['peaks_yx']),
                 'notch fallback mismatch')
        result.update(state='fallback' if d['failed'] else 'peaks', peaks=len(d['peaks_yx']),
                      candidates=d['candidates'], removed_band_fraction=d['removed_band_fraction'])
    elif op == 'Lattice':
        _require(d['failed'] == (d['fallback'] == 'Q20') == (not d['stable']),
                 'lattice fallback mismatch')
        result.update(state='stable' if d['stable'] else 'fallback', peaks=d['peaks'],
                      mean_support=d['mean_support'], no_support=d['no_support'])
    return result


def _solver_row(identity, meta, ref, result):
    op = identity['op']
    diag = meta['diagnostics']
    d = diag['registration'] if op == 'R02' else diag
    _require(_number(meta['solver_ms']), 'invalid quality solver time')
    rec = dict(identity, **result, solver_ms=meta['solver_ms'], diagnostics=_json(diag),
               iterations=d.get('iterations'), converged=d.get('converged'),
               degenerate=d.get('degenerate'), failed=d.get('failed'),
               stop=d.get('stop') or d.get('reason'), relative_fit=d.get('relative_fit'),
               reconstruction_linf=d.get('reconstruction_linf', d.get('reconstruction_max_abs')),
               residual_energy_fraction=d.get('residual_energy_fraction'))
    if op in structures.SPECS:
        rec.update(_search(op, d))
    if op in bank.INDEX and bank.INDEX[op][1] in bank.PAIRS:
        rec['state'] = 'no_fit' if ref['no_fit'] else 'fitted'
    return rec


def _inputs(jobs, roster, images):
    """Join by identity. Every scored response must match a sealed prediction once."""
    key = ['uid', 'arm', 'method']
    cols = CLASS + ['group', 'kind', 'score', 'empty', *OUTCOMES]
    scored = images.set_index(key, verify_integrity=True)[cols].to_dict('index')
    frames, components, packets = [], [], []
    banks = defaultdict(dict)
    seen, shared, ordered = set(), {}, {}
    for j in sorted(jobs, key=lambda v: (v['cat'], v['arm'], v['op'])):
        cat, arm, op = j['cat'], j['arm'], j['op']
        _require((cat, arm, op) not in seen, 'duplicate quality job')
        seen.add((cat, arm, op))
        req, preds, info, folds, hashes = _read_job(j)
        db = roster[req['queries'][0]['uid']]['dataset']
        cell = dict(db=db, category=cat, arm=arm, op=op, task=j['task'])
        packets.append(dict(cell, **hashes, reference=_json(info), protocol=req['protocol']))
        for field in ('protocol', 'native', 'size', 'support', 'queries'):
            index = (cat, arm, field) if field != 'protocol' else field
            _require(shared.setdefault(index, req[field]) == req[field], f'inconsistent {field}')
        for i, ref in enumerate(req['reference']):
            _require(ordered.setdefault((cat, i), ref['uid']) == ref['uid'] and
                     shared.setdefault((cat, arm, i), ref) == ref, 'non-nested reference order')
        if op in bank.INDEX:
            k, kind = bank.INDEX[op]
            banks[db, cat, arm, k][kind] = cell, info, folds
        for i, p in enumerate(preds):
            uid = p['uid']
            support = i < len(req['support'])
            if support:
                # Each calibration UID represents a separate normal group (prepare.py).
                r = roster.get(uid, {})
                group, kind, light = r.get('group', uid), 'normal', r.get('lighting')
            else:
                r = roster[uid]
                group, light = r['group'], r.get('lighting')
                kind = 'tiny' if r['tiny'] else 'normal'
                _require((r['dataset'], r['category']) == (db, cat) and bool(r['label']) == bool(r['tiny']),
                         'query identity conflict')
            identity = dict(cell, uid=uid, group=group, lighting=light, kind=kind,
                            role='calibration' if support else 'query')
            values = {}
            expected = p['scores'] if support else p['methods']
            _require(set(expected) == set(j['methods']), 'missing or extra response')
            for name, item in expected.items():
                if support:
                    values[name] = dict(score=item)
                else:
                    image = scored.pop((uid, arm, name))
                    _require(all(image[k] == identity[k] for k in CLASS + ['kind', 'group']) and
                             image['score'] == item['score'] and image['empty'] == item['empty'],
                             'scored image does not match packet')
                    for field in ('coverage', 'miss'):
                        value = image[field]
                        _require(pd.isna(value) if kind == 'normal' else 0 <= value <= 1,
                                 'incorrect localization support')
                    values[name] = {k: image[k] for k in ['score', 'empty', *OUTCOMES]}
                    values[name]['map_sha256'] = item['map_sha256']
                _require(_number(values[name]['score']), 'invalid response score')
            row = _solver_row(identity, p['meta'], info, values[op])
            frames.append(row)
            if op in modes.SPECS:
                components.extend(_mode_rows(identity, p['meta']['diagnostics'], j['methods'], values))
            if op == 'Notch' and not support:
                row.update({f'base_{k}': v for k, v in values['Notch_base'].items()})
    _require(seen and not scored, 'missing packet or extraneous scored images')
    return pd.DataFrame(frames), pd.DataFrame(components), pd.DataFrame(packets), banks


def _class_stats(rows, keys, means, totals=(), maxima=(), stops=False):
    """Counts never undergo the nested mean. Undefined diagnostics stay blank."""
    fields = list(dict.fromkeys([*means, *totals, *maxima]))
    data = rows.reindex(columns=keys + ['group', *fields]).copy()
    data[fields] = data[fields].astype(float)
    g = data.groupby(keys)
    result = g.size().rename('frames').to_frame()
    result['groups'] = g.group.nunique()
    result[means] = data.groupby(keys + ['group'])[means].mean().groupby(keys).mean()
    if totals:
        result[list(totals)] = g[list(totals)].sum(min_count=1)
    for name in maxima:
        result[name+'_max'] = g[name].max()
    if stops:
        result['stop_counts'] = rows.groupby(keys).stop.agg(_counts)
    return result


def _solver_table(rows):
    x = rows[CELL + ['group', 'solver_ms', 'iterations', 'relative_fit', 'residual_energy_fraction',
                     'converged', 'degenerate', 'failed', 'empty', 'reconstruction_linf', 'stop']].copy()
    x['convergence_n'] = x.converged.notna()
    x['unconverged'] = x.converged.eq(False).where(x.converged.notna())
    x['solver_ms_total'] = x.solver_ms
    x['empty_maps'] = x['empty']
    return _class_stats(x, CELL,
                        ['solver_ms', 'iterations', 'relative_fit', 'residual_energy_fraction'],
                        ['solver_ms_total', 'convergence_n', 'unconverged', 'degenerate',
                         'failed', 'empty_maps'], ['iterations', 'reconstruction_linf'], True).reset_index()


def _mode_table(rows):
    if rows.empty:
        return pd.DataFrame(columns=CELL + ['method'])
    x = rows.copy()
    for k in ('stop', 'noise_threshold', 'radius', 'sifts'):
        if k not in x:
            x[k] = None
    x['diagnostic_n'] = x[['noise_threshold', 'radius', 'sifts']].notna().any(axis=1)
    return _class_stats(x, CELL + ['method'],
                        ['score', *OUTCOMES, 'angle_deg', 'noise_threshold', 'center_x',
                         'center_y', 'radius', 'held_sweeps', 'sifts', 'maxima', 'minima',
                         'largest_radius', 'update_energy_ratio', 'residual_energy_fraction'],
                        ['empty', 'diagnostic_n', 'zero_direction', 'inactive', 'nearby', 'extracted'],
                        stops=True).reset_index()


def _search_table(rows):
    x = rows[rows.op.isin(structures.SPECS)].copy()
    if x.empty:
        return pd.DataFrame(columns=CELL)
    x['tests_per_frame'] = x.tests
    x['fallback'] = x.state.eq('fallback').where(x.op.isin(['Lattice', 'Notch']))
    x['stable'] = x.state.eq('stable').where(x.op == 'Lattice')
    table = _class_stats(x, CELL + ['null', 'correction'],
                         ['tests_per_frame', 'accepted_rate', 'mean_support', 'removed_band_fraction',
                          'anchors', 'effective_degree', 'log10_shape_tests_upper'],
                         ['tests', 'failed', 'stable', 'fallback', 'peaks', 'candidates',
                          'no_support', 'accepted', 'fallback_blocks', 'rejected_degenerate',
                          'rejected_peak_ratio', 'rejected_shift_limit', 'exposed_block_pixels',
                          'adjacent_valid', 'adjacent_equal', 'blocks', 'isolated', 'significant',
                          'tests_17', 'tests_33', 'root_threshold_trials', 'components_5permille',
                          'components_20permille', 'components_50permille'], stops=True)
    table['block_success_fraction'] = table.accepted / table.tests.where(table.tests > 0)
    return table.reset_index()


def _rollup(cells, keys, means, counts, unit):
    """Build database and two-database summaries from a complete class grid."""
    by_db = cells.groupby(keys + ['db'])
    db = by_db[means].mean()
    db[counts] = by_db[counts].sum()
    db['classes'] = cells[unit].gt(0).groupby(keys + ['db']).sum()
    db['classes_planned'] = by_db.size()
    db['databases'] = db.classes.gt(0).astype(int)
    db = db.reset_index()
    summary = db.groupby(keys)
    both = summary[means].mean().where(summary[means].count().eq(2))
    sizes = counts + ['classes', 'classes_planned', 'databases']
    both[sizes] = summary[sizes].sum()
    both['db'] = 'both'
    both['min_classes_per_db'] = summary.classes.min()
    db['min_classes_per_db'] = db.classes
    out = pd.concat([both.reset_index(), db], ignore_index=True)
    out['status'] = np.select(
        [out[unit].eq(0), out.db.eq('both') & out.databases.lt(2),
         out.classes.lt(out.classes_planned), out.min_classes_per_db.lt(2)],
        ['descriptive_empty', 'descriptive_missing_db', 'descriptive_partial_classes',
         'descriptive_few_classes'], default='descriptive')
    return out[keys + ['db', 'status', *sizes, *means]]


def _comparisons():
    yield 'Lattice', 'Q20', ['stable', 'fallback']
    yield 'Notch', 'Q20', ['peaks', 'fallback']
    yield 'Notch', 'Notch_base', ['peaks', 'fallback']
    yield 'BlockPC', 'R02', ['all_accepted', 'partial', 'all_rejected']
    for k in (4, 16):
        for control in ('Y', 'Pair'):
            yield f'K{k}Wiener', f'K{k}{control}', ['fitted', 'no_fit']


def _conditions(rows):
    """Form each contrast on identical UIDs before conditioning or averaging."""
    keys = ['arm', 'op', 'control', 'condition', 'kind']
    index = keys + CLASS
    ids = ['arm', 'uid', *CLASS, 'kind', 'group']
    means = OUTCOMES + ['control_'+k for k in OUTCOMES]
    counts = ['frames', 'groups', 'opened_n', 'equal_maps', 'control_failed',
              'frames_up', 'frames_down', 'groups_up', 'groups_down']
    q = rows[rows.role == 'query']
    grids, matched, strata = [], [], []
    for op, control, states in _comparisons():
        x = q[q.op == op].copy()
        if x.empty:
            continue
        _require(x.state.isin(states).all(), f'unknown {op} condition')
        fields = ['map_sha256', *OUTCOMES]
        if control == 'Notch_base':
            for k in fields:
                x['control_'+k] = x['base_'+k]
            x['control_failed'] = None
        else:
            y = q[q.op == control][ids + fields + ['failed']]
            y = y.rename(columns={k: 'control_'+k for k in [*fields, 'failed']})
            x = x.merge(y, on=ids, how='left', validate='one_to_one')
            _require(x.control_map_sha256.notna().all(), f'missing {control} in {op} comparison')
        x['control'] = control
        x['equal_maps'] = x.map_sha256.eq(x.control_map_sha256)
        if control == 'Notch_base' or op.endswith('Wiener'):
            fallback = x.state.isin(['fallback', 'no_fit'])
            _require(x.loc[fallback, 'equal_maps'].all(), f'{op} fallback differs from {control}')
        x['opened_n'] = x.opened.notna() & x.control_opened.notna()
        x[['opened', 'control_opened']] = x[['opened', 'control_opened']].where(x.opened_n)
        x['frames_up'] = x.coverage.gt(x.control_coverage).where(x.kind.eq('tiny'))
        x['frames_down'] = x.coverage.lt(x.control_coverage).where(x.kind.eq('tiny'))
        x = x[ids + ['op', 'control', 'state', 'task', 'control_failed', 'equal_maps',
                     'opened_n', 'frames_up', 'frames_down', *means]]
        matched.append(x)
        grid = x[['op', 'control', 'arm', *CLASS]].drop_duplicates()
        for state in ['all', *states]:
            for kind in ('normal', 'tiny'):
                grids.append(grid.assign(condition=state, kind=kind))
        strata.extend([x.assign(condition='all'), x.assign(condition=x.state)])
    if not matched:
        return tuple(pd.DataFrame(columns=keys) for _ in range(3))
    full = pd.concat(strata, ignore_index=True)
    details = _class_stats(full, index, means, counts[2:-2])
    group = full.groupby(index + ['group'])[['coverage', 'control_coverage']].mean()
    change = group.coverage - group.control_coverage
    for name, signs in [('groups_up', change > 0), ('groups_down', change < 0)]:
        details[name] = signs.groupby(index).sum()
    details = details.reindex(pd.concat(grids, ignore_index=True).set_index(index).index)
    details[counts] = details[counts].fillna(0)
    summary = _rollup(details, keys, means, counts, 'frames')
    details = details.reset_index()
    details['status'] = np.where(details.frames.eq(0), 'descriptive_empty', 'descriptive')
    for table in (details, summary):
        table['delta'] = table.coverage - table.control_coverage
        for unit in ('frames', 'groups'):
            cols = [unit+'_up', unit+'_down']
            table[unit+'_equal'] = table[unit] - table[cols].sum(axis=1)
            table.loc[table.kind != 'tiny', cols + [unit+'_equal']] = np.nan
        table.loc[table.control != 'R02', 'control_failed'] = np.nan
    return pd.concat(matched, ignore_index=True), details, summary


def _check_same_support(wiener, pair):
    _require(all(wiener[k] == pair[k] for k in PAIR_INFO), 'Pair/Wiener support mismatch')


def _wiener_rows(db, cat, arm, k, records):
    """Validate block identities for the full bank and each omit-one fit separately."""
    _, win, folds = records['Wiener']
    _, pair, pairs = records['Pair']
    _, _, ys = records['Y']
    thresholds = ['pair_r', 'pair_std_min', 'pair_block']
    settings = [OPS[f'K{k}{name}']['setup'] for name in bank.PAIRS]
    _require(all(settings[0][t] == settings[1][t] for t in thresholds), 'pair criteria mismatch')
    _check_same_support(win, pair)
    for w, p, y in zip(folds, pairs, ys):
        _check_same_support(w, p)
        _require(w['uid'] == p['uid'] == y['uid'] and
                 w['matched_Y_rmse'] == p['matched_Y_rmse'], 'holdout baseline mismatch')
        if w['no_fit']:
            _require(w['rmse'] == p['rmse'] == y['rmse'], 'no-fit holdout did not use Y')
        data = dict(db=db, category=cat, arm=arm, k=k, uid=w['uid'],
                    **{field: w[field] for field in PAIR_INFO[:-2]})
        for scope in ('all', 'no_fit' if w['no_fit'] else 'fitted', 'fitted_pixels'):
            if scope == 'fitted_pixels':
                if w['no_fit']:
                    continue
                errors = w['matched_rmse'], p['matched_rmse'], w['matched_Y_rmse']
            else:
                errors = w['rmse'], p['rmse'], y['rmse']
            yield dict(data, scope=scope, wiener_rmse=errors[0], pair_rmse=errors[1],
                       y_rmse=errors[2])


def _wiener_table(comparisons):
    keys = ['arm', 'k', 'scope']
    if not comparisons:
        return pd.DataFrame(columns=keys)
    index = keys + CLASS
    x = pd.DataFrame(comparisons)
    counts = ['folds', 'blocks', 'fitted_blocks', 'pixels', 'fitted_pixels',
              'corresponding_pairs', 'possible_pairs']
    means = ['wiener_rmse', 'pair_rmse', 'y_rmse']
    x['folds'] = 1
    for control in ('y', 'pair'):
        change = x.wiener_rmse - x[control+'_rmse']
        for field, event in [('improved', change < 0), ('degraded', change > 0), ('equal', change == 0)]:
            name = field+'_vs_'+control
            x[name] = event.astype(int)
            counts.append(name)
    by_cell = x.groupby(index)
    classes = by_cell[means].mean().join(by_cell[counts].sum())
    # Include conditions absent from every class, such as no fitted reference pair.
    base = x[['arm', 'k', *CLASS]].drop_duplicates()
    grid = pd.concat([base.assign(scope=s) for s in ('all', 'fitted', 'no_fit', 'fitted_pixels')])
    classes = classes.reindex(grid.set_index(index).index)
    classes[counts] = classes[counts].fillna(0)
    summary = _rollup(classes, keys, means, counts, 'folds')
    classes = classes.reset_index()
    classes['status'] = np.where(classes.folds.eq(0), 'descriptive_empty', 'descriptive')
    summary['category'] = 'all'
    result = pd.concat([classes, summary], ignore_index=True)
    for control in ('y', 'pair'):
        result['delta_vs_'+control] = result.wiener_rmse - result[control+'_rmse']
    return result


def _bank_tables(banks):
    detail, summaries, contrasts = [], [], []
    for (db, cat, arm, k), records in sorted(banks.items()):
        if 'Wiener' in records:
            _require({'Y', 'Pair'} <= records.keys(), 'Wiener controls missing')
            contrasts.extend(_wiener_rows(db, cat, arm, k, records))
        for kind, (cell, info, folds) in sorted(records.items()):
            for rank, f in enumerate(folds, 1):
                detail.append(dict(cell, k=k, rank=rank, **{**f, 'train': _json(f['train'])}))
            summary = dict(db=db, category=cat, arm=arm, op=cell['op'], k=k, train=k-1,
                           folds=len(folds), distinct=len({f['uid'] for f in folds}),
                           mean_response=np.mean([f['mean'] for f in folds]),
                           mean_top=np.mean([f['top'] for f in folds]),
                           fit_ms=info['ms'], diagnostic_ms=info['diagnostic_ms'])
            if kind in (*bank.PAIRS, 'Y'):
                summary['rmse'] = np.mean([f['rmse'] for f in folds])
            if kind in bank.PAIRS:
                summary.update({key: info[key] for key in PAIR_INFO[:-2]})
                spec = OPS[cell['op']]['setup']
                summary.update(pair_r=spec['pair_r'], pair_std_min=spec['pair_std_min'],
                               gain_rms=info.get('gain_rms'), no_fit_folds=sum(f['no_fit'] for f in folds),
                               loo_fitted_blocks=sum(f['fitted_blocks'] for f in folds),
                               same_support='verified' if 'Wiener' in records else None)
            summaries.append(summary)
    return pd.DataFrame(detail), pd.DataFrame(summaries), _wiener_table(contrasts)


def summarize(jobs, out, roster, images):
    """Validate and describe sealed quality jobs for one fixed 10% image table.

    The caller supplies an existing private output directory. Compact tables
    preserve integer counts and round means to eight significant digits.
    Frame and fold evidence use full precision.
    RMSE differences are Wiener minus control, so a negative value improves.
    Conditional localization differences are method minus control (0–1).
    """
    frames, components, packets, banks = _inputs(jobs, roster, images)
    folds, loo, wiener = _bank_tables(banks)
    paired, classes, conditions = _conditions(frames)
    tables = {
        'diag_solvers.csv': _solver_table(frames),
        'diag_modes.csv': _mode_table(components),
        'diag_search.csv': _search_table(frames),
        'diag_conditions.csv': conditions,
        'diag_loo.csv': loo,
        'diag_wiener.csv': wiener,
        'diag_packets.csv': packets,
        'diag_frames.csv': frames,
        'diag_mode_frames.csv': components,
        'diag_condition_frames.csv': paired,
        'diag_condition_classes.csv': classes,
        'diag_folds.csv': folds,
    }
    for name, table in tables.items():
        if len(table.columns):
            table.to_csv(out/name, index=False, encoding='utf-8',
                         float_format=_compact if name in COMPACT else None)
