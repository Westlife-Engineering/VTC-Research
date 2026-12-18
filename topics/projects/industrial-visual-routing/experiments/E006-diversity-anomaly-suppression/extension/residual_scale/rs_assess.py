"""P25 static calibration, P22 point screens and paired whole-group uncertainty."""

import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from extension.residual_scale import rs_process as producer, rs_plan as plan, rs_routes
from extension.residual_scale.rs_effects import (
    ALARMS, CONTROLS, CONTROL_GROUPS, CONTROL_METRICS, ENDPOINTS, SPECS, TRANSITIONS,
    comparisons, control_details, joint_tables, score_signatures, transfer_tables,
)
from extension.challengers import assess_static as prior
from analysis6 import keyed, tabulate
from authority import AUTH, SOURCE, allocate
from common6 import ALL, DIRECT, DS, HERE, R, csv_rows, digest, hashfile, load, publish, put, require, run_dir
from statistics6 import calibrate, read_calibration
import draw_run
import route_statistics as stats


BASE = prior.ARMS
ARMS = BASE + tuple(rs_routes.ARMS)
NAME = 'residual-scale-assessment-'
LOCK = plan.ROOT / 'static-assessment.json'
SUMMARY = plan.ROOT / 'static-summary'
CONTROL_CSV = HERE / 'extension/pressure/results/grid/controls.csv'
SOURCES = (
    'PLAN.md', 'STATIC.md', 'rs_assess.py', 'rs_effects.py', 'test_rs_assess.py',
    '../authority.py', '../operations/control.py', '../operations/context.py',
    '../route_statistics.py', '../draw_run.py', '../paired_subset.py', '../cross_audit.py',
    '../conditional/resample.py', '../adaptive/normal_support.py', '../adaptive/policy_run.py',
    '../challengers/assess_static.py', '../control_bands.py',
    '../../statistics6.py', '../../stats_bootstrap6.py', '../../stats_tables6.py', '../../analysis6.py',
    '../../verification/archived.py',
)
require(len(ARMS) == len(set(ARMS)) == 302 and BASE[:len(ALL)] == ALL and len(BASE) == 231
        and set(rs_routes.ANCHORS) <= set(BASE) and set(CONTROLS) <= set(BASE),
        'P25 assessment inventory')


@lru_cache(maxsize=1)
def _install_archive():
    from verification.archived import install
    return install()


def parents(ds):
    require(ds in DS, 'unknown P25 dataset')
    return (*[plan.site_plan.original(p, ds) for p in ('cal', 'test')], *prior.parents(ds),
            plan.tag('cal', ds), plan.tag('test', ds), prior.NAME + ds)


def definition():
    _install_archive()
    protocol = plan.check()
    upstream = prior.check()
    record = plan.read(plan.LOCK)
    require(record['spec']['parents']['f155'] == prior.cp.factor_stamp()
            and hashfile(SOURCE) == AUTH, 'P25 signed source or authority changed')
    return dict(protocol=protocol, protocol_sha256=plan.file_hash(plan.LOCK), static=upstream,
                static_sha256=plan.file_hash(prior.LOCK), authorization=AUTH,
                prior_receipts={ds: plan.file_hash(run_dir(prior.NAME + ds) / 'report/accepted.json') for ds in DS},
                sources={name: hashfile(plan.DIR / name) for name in SOURCES},
                original_quality_sha256=hashfile(HERE / 'results/quality.csv'),
                P22_controls_sha256=hashfile(CONTROL_CSV), arms=list(ARMS),
                endpoints=list(ENDPOINTS), witnesses=list(rs_routes.ANCHORS),
                controls={k: list(v) for k, v in CONTROL_GROUPS.items()},
                comparisons={k: [list(pair) for pair in v] for k, v in comparisons().items()},
                metrics=list(stats.METRICS), draws=stats.REPS, seed=stats.SEED)


@contextmanager
def _lock(name):
    plan.ROOT.mkdir(parents=True, exist_ok=True)
    with (plan.ROOT / (name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def seal():
    with _lock('static-assessment-seal'):
        def unregistered():
            return all(not (R / 'control' / (plan.tag(p, ds) + '-id')).exists()
                       for p in ('cal', 'test') for ds in DS)

        require(not LOCK.exists() and unregistered(), 'freeze P25 static assessment before calibration registration')
        before = definition()
        suite = unittest.defaultTestLoader.loadTestsFromName('extension.residual_scale.test_rs_assess')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        require(result.wasSuccessful() and not result.skipped and result.testsRun
                and before == definition() and unregistered(), 'P25 static tests, timing or source mismatch')
        put(LOCK, dict(definition=before, stamp=digest(before), tests=result.testsRun, sealed=time.time()), pretty=True)
        return check()


def check():
    record = plan.read(LOCK)
    require(not LOCK.stat().st_mode & 0o222 and record['definition'] == definition()
            and record['stamp'] == digest(record['definition']), 'P25 static assessment source changed')
    return record['stamp']


def join(original, p25):
    query, old = original
    rows, new = p25
    require(query == rows and old.shape == (len(query), len(BASE))
            and new.shape == (len(rows), len(ALL) + len(rs_routes.ARMS))
            and old.dtype == new.dtype == np.float64
            and np.array_equal(old[:, :len(ALL)], new[:, :len(ALL)]),
            'P25 signed sample or shared E006 score mismatch')
    scores = np.column_stack((old, new[:, len(ALL):]))
    require(np.isfinite(scores).all(), 'incomplete P25 static columns')
    return query, scores


def matrices(phase, ds, protocol=None):
    """Return signed (official samples, FP64 scores) in ARMS order for cal or test."""
    require(phase in ('cal', 'test') and ds in DS, 'P25 static matrices require calibration or test')
    _install_archive()
    stamp = plan.check() if protocol is None else protocol
    return join(prior.matrices(phase, ds), producer.load_scores(phase, ds, stamp))


def thresholds(ds, cal, protocol=None):
    """Recalibrate all endpoints and require exact reproduction of signed cutoffs."""
    _install_archive()
    stamp = plan.check() if protocol is None else protocol
    q, x = cal
    result = calibrate(ds, q, x, arm_ids=ARMS)
    original = prior.combine(ds, (q, x[:, :len(BASE)]))
    folder = run_dir(plan.tag('cal', ds))
    marker = plan.read(folder / 'accepted.json')
    path = folder / 'cuts.json'
    require(marker['experiment'] == stamp and marker['cuts_sha256'] == plan.file_hash(path)
            and not path.stat().st_mode & 0o222, 'P25 cutoff source mismatch')
    new = read_calibration(path)
    new_columns = tuple(ARMS.index(a) for a in plan.columns('cal'))
    require(new == calibrate(ds, q, x[:, new_columns], arm_ids=plan.columns('cal')),
            'P25 cutoff reconstruction mismatch')
    require(set(result.cuts) == set(original.cuts) == set(new.cuts)
            and all(result.cuts[cat][arm] == o.cuts[cat][arm]
                    for o in (original, new) for cat in result.cuts for arm in o.arm_ids),
            'P25 cutoff union drift')
    return result


def _reproduce_prior(ds, tables):
    stats.parent_check(ds, tables['quality'])
    view = dict(quality=('arm',), by_product=('category', 'arm'), thresholds=('category', 'arm'))
    stamp = plan.read(LOCK)['definition']['static']
    for table, keys in view.items():
        old = keyed(stats.read(prior.NAME + ds, table, stamp), *keys)
        current = keyed([r for r in tables[table] if r['arm'] in BASE], *keys)
        require(old.keys() == current.keys(), f'P25 archived {table} dimensions')
        for key, row in old.items():
            found = current[key]
            if table == 'quality':
                fields = (*stats.METRICS, 'high_texture_fp', 'micro_tp_at_05', 'micro', 'normal', 'positive')
            elif table == 'by_product':
                fields = stats.RAW
            else:
                fields = ('cutoff', 'n', 'rank', 'ties', 'false_positives')
            require(row['dataset'] == ds and all(abs(float(row[k]) - float(found[k])) < 1.e-12 for k in fields),
                    f'P25 archived {table} drift: {key}')

    p22 = [r for r in csv_rows(CONTROL_CSV) if r['dataset'] == ds]
    point = {r['arm']: r for r in tables['quality']}
    require(tuple(r['arm'] for r in p22) == CONTROLS, 'P22 control order')
    for row in p22:
        require(all(abs(float(row[k]) - float(point[row['arm']][k])) < 1.e-12 for k in CONTROL_METRICS),
                'P22 control changed: ' + row['arm'])


def _check_tables(tables, categories):
    families = comparisons()
    edges = tuple((group, a, b) for group, pairs in families.items() for a, b in pairs)
    keys = ('group', 'arm', 'reference')
    point = keyed(tables['quality'], 'arm')
    totals = keyed(tables['transfers'], *keys)
    details = keyed(tables['by_product_transfers'], *keys, 'category')
    pairs = keyed(tables['paired'], *keys, 'metric')
    require(tuple(point) == ARMS and tuple(totals) == edges
            and len(details) == len(edges) * len(categories)
            and len(pairs) == len(edges) * len(stats.METRICS), 'P25 report coverage')

    for edge, record in totals.items():
        for metric in (*ALARMS, 'images', 'score_changed'):
            columns = ('n', *TRANSITIONS) if metric in ALARMS else ()
            fields = [metric + '_' + k for k in columns] if columns else [metric]
            if columns:
                require(sum(record[k] for k in fields[1:]) == record[fields[0]], 'P25 transfer denominator')
            require(all(record[k] == sum(details[(*edge, cat)][k] for cat in categories) for k in fields),
                    'P25 product transfers do not sum to pooled transfers')
        group, a, b = edge
        for metric in stats.METRICS:
            row = pairs[group, a, b, metric]
            require(abs(point[a][metric] - point[b][metric] - row['delta']) < 1.e-12
                    and row['valid'] == row['joint_valid'] == stats.REPS
                    and row['family'] == len(families[group]), 'P25 paired point or family drift')
            if metric in ALARMS:
                require(record[metric + '_plus'] - record[metric + '_minus'] == row['delta'],
                        'P25 paired point must match alarm transfers')
            if group == 'adjacent':
                reverse = pairs[group, b, a, metric]
                require(row['delta'] == -reverse['delta'] and row['radius'] == reverse['radius']
                        and abs(row['low'] + reverse['high']) < 1.e-12
                        and abs(row['high'] + reverse['low']) < 1.e-12, 'P25 adjacent reversal drift')


def _family_bands(pairs, signatures):
    identity = {r['arm']: (r['cal_sha256'], r['test_sha256']) for r in signatures}
    seen = set()
    families = {}
    for row in pairs:
        # An edge and its inverse carry the same resampling information.
        left, right = identity[row['arm']], identity[row['reference']]
        key = (row['group'], row['metric'])
        edge = (key, *sorted((left, right)))
        distinct = left != right and edge not in seen
        seen.add(edge)
        row.update(score_identical=int(left == right), distinct_score_pair=int(distinct))
        group = families.setdefault(key, dict(dataset=row['dataset'], group=row['group'], metric=row['metric'],
                                               comparisons=row['family'], radius=row['radius'],
                                               joint_valid=row['joint_valid'], distinct_score_pairs=0))
        require(group['radius'] == row['radius'] and group['joint_valid'] == row['joint_valid'],
                'P25 family belongs to multiple simultaneous intervals')
        group['distinct_score_pairs'] += int(distinct)
    return list(families.values())


def _saved_file(path, rows, verify):
    raw = tabulate(rows)
    signature = sha256(raw).hexdigest()
    if not path.exists() and not verify:
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', delete=False) as stream:
            partial = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
                partial.chmod(0o400)
                publish(partial, path)
            finally:
                partial.unlink(missing_ok=True)
    require(not path.stat().st_mode & 0o222 and hashfile(path) == signature, 'P25 published table drift: ' + str(path))
    return dict(rows=len(rows), bytes=len(raw), sha256=signature)


def _save(folder, tables, stamp, inputs, verify):
    files = {key: _saved_file(folder / (key + '.csv'), value, verify) for key, value in tables.items()}
    stats.fixed(folder / 'accepted.json', dict(stamp=stamp, inputs=inputs, files=files), verify)


def _read(folder, name, stamp, inputs):
    marker = folder / 'accepted.json'
    accepted = plan.read(marker)
    require(not marker.stat().st_mode & 0o222 and accepted['stamp'] == stamp and accepted['inputs'] == inputs
            and name in accepted['files'], 'P25 report receipt mismatch')
    path = folder / (name + '.csv')
    expected = accepted['files'][name]
    require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == expected['sha256'], 'P25 report table changed')
    rows = csv_rows(path)
    require(len(rows) == expected['rows'], 'P25 report table size changed')
    return rows


def _input_receipts(ds, stamp):
    tag = NAME + ds
    folder = run_dir(tag)
    config = plan.read(folder / 'config.json')
    require(config['authorization'] == AUTH and config['scope']['design'] == stats.versioned(ds, ARMS, stamp, parents(ds))
            and config['scope']['coordinator'] == hashfile(draw_run.__file__), 'P25 static Run provenance')
    return folder, {'draws': plan.file_hash(folder / 'accepted.json'), 'config': plan.file_hash(folder / 'config.json')}


def read_table(ds, name):
    """Read one verified per-dataset CSV as a list of string-valued dictionaries."""
    stamp = check()
    folder, inputs = _input_receipts(ds, stamp)
    return _read(folder / 'report', name, stamp, inputs)


def read_draws(ds):
    """Read verified metric draws, product point arrays and ordered product names."""
    stamp = check()
    _input_receipts(ds, stamp)
    return stats.read_draws(NAME + ds, ds, ARMS, stamp, parents(ds))


def run(ds, workers=1, verify=False):
    require(ds in DS and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P25 CPU assessment')
    start = time.time()
    with _lock('static-assessment-' + ds):
        stamp = check()
        record = plan.read(LOCK)
        protocol = record['definition']['protocol']
        for phase in ('cal', 'test'):
            scope = plan.read(run_dir(plan.tag(phase, ds)) / 'config.json')
            require(scope['created'] > record['sealed'], 'P25 static assessment followed stage registration')

        cal, test = (matrices(phase, ds, protocol) for phase in ('cal', 'test'))
        q, x = test
        cuts = thresholds(ds, cal, protocol)
        inputs = parents(ds)
        name = NAME + ds
        # The SDK remains usable when another caller imported the legacy coordinator first.
        draw_run.allocate = allocate
        draw_run.registered(name, ds, ARMS, cal, test, cuts, stamp, inputs, workers, verify)
        est, products, categories = stats.read_draws(name, ds, ARMS, stamp, inputs)
        tables = stats.tables(ds, ARMS, q, x, cuts, est, products, categories)
        _reproduce_prior(ds, tables)
        for j, row in enumerate(tables['quality']):
            arm = row['arm']
            row.update(tp_at_05=float(products['tp_at_05'][:, j].sum()),
                       role=('direct_expert' if arm in DIRECT else 'uncompressed' if arm == 'D'
                             else 'p25_new' if arm in rs_routes.ARMS else 'p25_witness' if arm in SPECS
                             else 'prior'),
                       **{k: SPECS.get(arm, {}).get(k) for k in ('lam', 'b', 'c')})
        families = comparisons()
        paired = list(stats.comparisons(ds, ARMS, est, families))
        transfers, details = transfer_tables(ds, ARMS, q, x, cuts.cuts, families)
        signatures = score_signatures(ds, ARMS, cal[1], x)
        tables.update(paired=paired, family_bands=_family_bands(paired, signatures), transfers=transfers,
                      by_product_transfers=details, score_signatures=signatures,
                      controls=list(control_details(ds, ARMS, q, x, tables['quality'])))
        _check_tables(tables, categories)
        require(stamp == check(), 'P25 sources changed during static assessment')
        folder, receipts = _input_receipts(ds, stamp)
        _save(folder / 'report', tables, stamp, receipts, verify)
        print('P25 static assessment', ds, len(tables), 'tables', 'seconds', time.time() - start, flush=True)


def _summary_inputs(stamp):
    folders = {}
    inputs = {}
    for ds in DS:
        folder, receipts = _input_receipts(ds, stamp)
        report = folder / 'report'
        folders[ds] = report, receipts
        inputs[ds] = plan.file_hash(report / 'accepted.json')
    return folders, inputs


def summarize(verify=False):
    with _lock('static-summary'):
        stamp = check()
        folders, inputs = _summary_inputs(stamp)
        sources = {key: {ds: _read(folder, key, stamp, receipts) for ds, (folder, receipts) in folders.items()}
                   for key in ('score_signatures', 'controls')}
        tables = joint_tables(ARMS, sources['score_signatures'], sources['controls'])
        require(_summary_inputs(stamp)[1] == inputs and check() == stamp, 'P25 summary sources changed')
        _save(SUMMARY, tables, stamp, inputs, verify)
        print('P25 static summary', len(tables['control_groups_joint']), 'group rows', flush=True)


def read_summary(name):
    """Read one verified cross-dataset static-screen CSV."""
    stamp = check()
    _, inputs = _summary_inputs(stamp)
    return _read(SUMMARY, name, stamp, inputs)


def audit(ds):
    from cross_audit import audit as independent
    stamp = check()
    protocol = plan.read(LOCK)['definition']['protocol']
    folder, inputs = _input_receipts(ds, stamp)
    cal, test = (matrices(phase, ds, protocol) for phase in ('cal', 'test'))
    return independent(ds, ARMS, *cal, *test, lambda key: _read(folder / 'report', key, stamp, inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('seal', 'check', 'summary', 'verify-summary'):
        sub.add_parser(action)
    for action in ('run', 'verify', 'audit'):
        command = sub.add_parser(action)
        command.add_argument('dataset', choices=DS)
        if action != 'audit':
            command.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P25 static assessment requires CPU runtime')
    if args.action in ('seal', 'check'):
        print('P25 static assessment seal', seal() if args.action == 'seal' else check(), flush=True)
    elif args.action in ('summary', 'verify-summary'):
        summarize(verify=args.action == 'verify-summary')
    elif args.action == 'audit':
        audit(args.dataset)
    else:
        run(args.dataset, args.workers, verify=args.action == 'verify')


if __name__ == '__main__':
    main()
