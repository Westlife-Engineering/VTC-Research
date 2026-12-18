"""Publish P5 tables from accepted CPU statistics and their signed inputs."""
import argparse
import csv
import io
from itertools import product
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

DIR = Path(__file__).resolve().parent
for folder in (DIR.parent, DIR.parent / 'adaptive', DIR.parent / 'severity'):
    sys.path.insert(0, str(folder))

from analysis6 import keyed, tabulate
from common6 import ALL, DIRECT, DS, EXTERNAL, INDUSTRIAL, PLAN, R, STUDY, cohort, digest, hashfile
from common6 import keyset, load, require, run_dir, sha
from statistics6 import _prepare, read_calibration
from design import ALL_ROWS
import assess_static as st
import cache_maps
import cross_routes
import draw_run
import freeze
import static_mechanism as sm

OUT = DIR / 'results' / 'evaluation'
LIMIT = 2_000_000
EPS = 4 * np.finfo(float).eps
PAIR_FIELDS = ('delta', 'low', 'high', 'valid', 'radius', 'joint_low', 'joint_high', 'joint_valid')
COUNTS = ('micro_tp', 'fp', 'tp')
MAIN = (*st.rs.METRICS, 'micro_tp_at_05')
SCREENS = (*st.rs.STANDARD, st.BASE, st.ON)
FAMILIES = st.families()
TERMS = dict(st.terms())
FROZEN_ARMS = keyed(ALL_ROWS, 'arm')


def signed_json(path):
    """Use the digest of the same bytes that supply the receipt."""
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def file_hash(path, expected):
    require(hashfile(path) == expected, f'SHA-256 mismatch: {path}')
    return expected


def seal_chain():
    """Verify the on-disk locks without installing, compiling, or invoking Git."""
    paths = (st.LOCK, st.cp.SEAL, freeze.LOCK)
    lock, challenge, factor = (signed_json(path) for path in paths)
    for (record, _), path in zip((lock, challenge, factor), paths, strict=True):
        require(record['stamp'] == digest(record['spec']), f'changed seal: {path}')
    stats, cp, grid = (entry[0] for entry in (lock, challenge, factor))
    spec = cp['spec']
    identity = dict(challenge=cp['stamp'], factor=grid['stamp'], arms=list(st.ARMS), seed=42,
                    draws=2000, files={a: hashfile(DIR / a) for a in st.SOURCES},
                    pairs={k: [list(t) for t in v] for k, v in FAMILIES.items()},
                    interactions=[[k, [list(t) for t in v]] for k, v in TERMS.items()])
    require(stats['spec'] == identity and stats['tests'] >= 5 and
            grid['frozen'] <= cp['sealed'] <= stats['sealed'], 'invalid P5 statistics seal')
    require(spec['factorial'] == grid['stamp'] and spec['parent'] == grid['spec']['parent_stamp'] and
            spec['manifest'] == factor[1] and spec['base'] == grid['spec']['archive'] == st.cp.BASE and
            grid['spec']['plan'] == PLAN and tuple(grid['spec']['all']) == st.PRIMARY and
            spec['extension_sources'] == st.cp.files() and tuple(spec['arms']) == st.NEW and
            tuple(spec['anchors']) == st.cp.ANCHORS and spec['phases'] == [list(p) for p in st.cp.PHASES] and
            (spec['seed'], spec['replicates']) == (42, 2000), 'invalid P5 inference seal')
    require(grid['spec']['sources'] == freeze.file_hashes() and
            spec['scales'] == st.cp.fits() and spec['cell'] == st.cp.cell_fingerprints(),
            'changed P5 input sources')
    for name, expected in spec['extension_sources'].items():
        relative = (DIR / name).resolve().relative_to(DIR.parent)
        file_hash(Path(cp['snapshot']) / relative, expected)
    for name, expected in grid['spec']['sources'].items():
        file_hash(Path(grid['path']) / name, expected)
    for tag, expected in grid['spec']['prior'].items():
        file_hash(run_dir(tag) / 'accepted.json', expected)
    binary = digest([hashfile(DIR / 'facility.cpp'), *cross_routes.FLAGS])
    file_hash(R / 'extension' / 'build' / f'facility-{binary}.so', spec['binary'])
    file_hash(Path(spec['tests']), spec['test_sha256'])
    normal = run_dir(st.cp.NORMAL)
    file_hash(normal / 'accepted.json', spec['normal'])
    file_hash(normal / 'index.json', spec['reference_index'])
    require(load(normal / 'accepted.json')['index_sha256'] == spec['reference_index'],
            'unbound normal reference index')
    return stats, [(path, value[1]) for path, value in zip(paths, (lock, challenge, factor), strict=True)]


def time_order(config, receipt, calibration=None, frozen=None):
    start = receipt['first_job_created']
    require(config['created'] <= start <= receipt['start'] < receipt['end'] <= receipt['sealed'],
            'invalid job chronology')
    if frozen is not None:
        require(frozen <= start, 'P5 statistics sealed after calibration jobs')
    if calibration is not None:
        delay_field = 'after_cal_s' if 'after_cal_s' in receipt else 'sealed_before_jobs'
        require(calibration['sealed'] <= start and
                receipt[delay_field] == start - calibration['sealed'] and
                receipt['calibration_sha256'] == calibration['calibration_sha256'],
                'test does not follow the signed calibration')


class Evidence:
    def __init__(self, ds, seal):
        self.ds = ds
        self.stamp = seal['stamp']
        self.rows = []
        self.frozen = seal['sealed']
        self.seal = seal['spec']

    def record(self, kind, path, expected, *, rows='', signed_by=None, check=True):
        if check:
            file_hash(path, expected)
        self.rows.append(dict(dataset=self.ds, kind=kind, path=path.relative_to(R).as_posix(),
                              sha256=expected, bytes=path.stat().st_size, rows=rows,
                              signed_by=signed_by.relative_to(R).as_posix() if signed_by else '',
                              protocol=self.stamp))

    def stage(self, phase, challenge, calibration=None):
        ds = self.ds
        module = st.cp if challenge else st.stages
        stamp = self.seal['challenge' if challenge else 'factor']
        arms = st.cp.SCORED if challenge else st.PRIMARY
        tag = module.tag(phase, ds)
        folder = run_dir(tag)
        accepted, cfg = folder / 'accepted.json', folder / 'config.json'
        rec, signed = signed_json(accepted)
        config, configured = signed_json(cfg)
        _, q = cohort(ds, phase)
        require(rec['experiment'] == stamp and rec['run'] == config['run'] == folder.name and
                config['tag'] == tag and config['plan'] == PLAN and
                rec['dataset'] == ds and rec['phase'] == phase and tuple(rec['arms']) == arms and
                rec['images'] == len(q) and rec['order'] == keyset(q), f'unbound receipt: {tag}')
        parents = module.dependencies(phase, ds)
        gates = module.gates(phase, ds)
        lock = st.cp.SEAL if challenge else freeze.LOCK
        scope = dict(experiment=stamp, phase=phase, dataset=ds, archive=st.cp.BASE,
                     dependencies=gates)
        if challenge:
            scope['protocol'] = hashfile(lock)
        else:
            scope.update(freeze_sha256=hashfile(lock), implementation='extension/pipeline.py')
            require(rec['parent'] == run_dir(freeze.original(phase, ds)).name,
                    f'unbound original run: {tag}')
        require(config['scope'] == scope and config['parents'] == [run_dir(p).name for p in parents],
                f'unbound configuration: {tag}')
        time_order(config, rec, calibration, self.frozen if challenge and phase == 'cal' else None)
        self.record(tag + '_accepted', accepted, signed, check=False)
        self.record(tag + '_config', cfg, configured, signed_by=accepted, check=False)
        jobs_path = folder / 'jobs.json'
        jobs, jobs_hash = signed_json(jobs_path)
        require(jobs_hash == rec['jobs_sha256'] and len(jobs) == rec['jobs'] and
                all(job['config'] == configured and job['run'] == folder.name and
                    job['phase'] == phase and job['dataset'] == ds and
                    job['experiment'] == stamp and job['gates'] == gates for job in jobs.values()),
                f'unbound job registrations: {tag}')
        self.record(tag + '_jobs', jobs_path, jobs_hash, rows=len(jobs), signed_by=accepted, check=False)
        index_path = folder / 'index.json'
        raw, raw_hash = signed_json(index_path)
        require(raw_hash == rec['index_sha256'] and raw.keys() == {row['id'] for row in q} and
                all(row['id'] == sid for sid, row in raw.items()), f'unbound raw index: {tag}')
        self.record(tag + '_index', index_path, raw_hash, rows=len(raw), signed_by=accepted, check=False)
        scores_path = folder / 'scores.npy'
        score_bytes = scores_path.read_bytes()
        require(sha(score_bytes) == rec['scores_sha256'], f'changed scores: {tag}')
        self.record(tag + '_scores', scores_path, rec['scores_sha256'], rows=len(q),
                    signed_by=accepted, check=False)
        x = np.load(io.BytesIO(score_bytes), allow_pickle=False)
        require(x.shape == (len(q), len(arms)) and x.dtype == np.float64 and np.isfinite(x).all(),
                f'invalid score matrix: {tag}')
        if phase == 'cal':
            path = folder / 'cuts.json'
            self.record(tag + '_cuts', path, rec['cuts_sha256'], rows=rec['thresholds'], signed_by=accepted)
            cuts = read_calibration(path)
            require(not path.stat().st_mode & 0o222 and cuts.digest == rec['calibration_sha256'] and
                    cuts.arm_ids == arms and len(cuts.rows) == rec['thresholds'],
                    f'unbound cutoffs: {tag}')
        return q, x, rec

    def mechanism_inputs(self, test):
        ds = self.ds
        where = cache_maps.path_for(ds, 'test')
        receipt = where / 'receipt.json'
        info, fingerprint = signed_json(receipt)
        parent = run_dir('test-' + ds) / 'accepted.json'
        require(info['parent'] == hashfile(parent) and info['keys'] == keyset(test) and
                info['images'] == len(test) and info['sources'] == hashfile(cache_maps.__file__) and
                info['maps'] == list(cache_maps.MAPS) and info['orders'] == list(cache_maps.ORDERS),
                'unbound original mechanism inputs')
        self.record('original_test_accepted', parent, info['parent'])
        self.record('mechanism_cache_receipt', receipt, fingerprint, check=False)
        for key in ('input', 'order'):
            self.record('mechanism_cache_' + key, where / (key + '.npy'), info[key + '_sha256'],
                        rows=len(test), signed_by=receipt)
        for phase in ('cal', 'test'):
            name = 'severity-' + freeze.original(phase, ds)
            prior = run_dir(name) / 'accepted.json'
            info, fingerprint = signed_json(prior)
            self.record('P3_direct_' + phase + '_accepted', prior, fingerprint, check=False)
            self.record('P3_direct_' + phase + '_scores', prior.with_name('scores.npy'),
                        info['scores_sha256'], signed_by=prior)

    def assessment(self, cal, test, cuts):
        ds = self.ds
        name = st.NAME + ds
        folder = run_dir(name)
        parent_tags = st.parents(ds)
        parent_ids = [run_dir(tag).name for tag in parent_tags]
        version = st.rs.versioned(ds, st.ARMS, self.stamp, parent_tags)
        parent_receipts = {r['path']: r['sha256'] for r in self.rows}
        require(all(parent_receipts[(run_dir(tag) / 'accepted.json').relative_to(R).as_posix()] ==
                    version['parents'][tag] for tag in parent_tags), 'changed upstream acceptance')
        cfg_path, stat_path = folder / 'config.json', folder / 'accepted.json'
        origin, configured = signed_json(cfg_path)
        stats, signed = signed_json(stat_path)
        categories = list(test.products)
        batches = st.rs.pieces(len(st.ARMS))
        require(origin['run'] == stats['run'] == folder.name and origin['tag'] == name and
                origin['plan'] == PLAN and origin['parents'] == parent_ids and
                origin['scope'] == dict(design=version, coordinator=hashfile(draw_run.__file__)) and
                stats['registered'] == configured and stats['config'] == version and
                stats['inputs'] == cal.sha256 and stats['outputs'] == test.sha256 and
                stats['thresholds'] == cuts.digest and stats['categories'] == categories and
                set(stats['batches']) == {str(begin) for begin, _ in batches},
                f'unbound statistics: {name}')
        self.record('statistics_config', cfg_path, configured, signed_by=stat_path, check=False)
        self.record('statistics_accepted', stat_path, signed, check=False)
        for begin, end in batches:
            batch = folder / 'batches' / f'{begin:05}' / 'accepted.json'
            piece, fingerprint = signed_json(batch)
            require(fingerprint == stats['batches'][str(begin)] and
                    set(piece['arrays']) == {'draws', 'summary'} and
                    piece['shape'] == [len(st.rs.METRICS), st.rs.REPS + 1, end - begin],
                    f'unbound statistics batch: {batch}')
            self.record('statistics_batch', batch, fingerprint, signed_by=stat_path, check=False)
            for key, value in piece['arrays'].items():
                self.record('statistics_' + key, batch.with_name(key + '.npy'), value,
                            signed_by=batch, check=False)
        draws, raw, read_categories = st.rs.read_draws(name, ds, st.ARMS, self.stamp, parent_tags)
        require(read_categories == categories, f'changed product order: {name}')
        report_path = folder / 'report' / 'accepted.json'
        report, recorded = signed_json(report_path)
        keys = report_keys(categories)
        require(report['stamp'] == self.stamp and report['source'] == signed and
                report['files'].keys() == keys.keys(), f'unbound report: {name}')
        self.record('report_accepted', report_path, recorded, signed_by=stat_path, check=False)
        signed_tables = {}
        for key, (columns, expected) in keys.items():
            path = report_path.with_name(key + '.csv')
            signature = report['files'][key]
            signed_tables[key] = signed_csv(path, signature, ds, columns, expected)
            self.record('report_' + key, path, signature['sha256'], rows=signature['rows'],
                        signed_by=report_path, check=False)
        require(hashfile(stat_path) == signed and hashfile(cfg_path) == configured and
                hashfile(report_path) == recorded, f'assessment changed while reading: {name}')
        return signed_tables, report['files'], draws, raw


def report_keys(categories):
    arms = set(st.ARMS)
    subgroups = ('positive', 'micro')
    pairs = {(group, a, b) for group, values in FAMILIES.items() for a, b in values}
    require(len(pairs) == 156 and len({(a, b) for _, a, b in pairs}) == 156, '156 distinct pairs')
    metrics = st.rs.METRICS
    cat_arms = set(product(categories, arms))
    return {
        'quality': (('arm',), {(a,) for a in arms}),
        'by_product': (('category', 'arm'), cat_arms),
        'thresholds': (('category', 'arm'), cat_arms),
        'intervals': (('group', 'arm', 'reference', 'metric'),
                      {(*key, m) for key, m in product(pairs, metrics)}),
        'interactions': (('contrast', 'metric'), set(product(TERMS, metrics))),
        'transfers': (('group', 'arm', 'reference'), pairs),
        'coverage': (('scope', 'arm', 'budget'),
                     set(product(subgroups, sm.ENDPOINTS, map(str, sm.RANKS)))),
        'localization': (('scope', 'field'), set(product(subgroups, sm.FIELDS))),
        'checks': (('category',), {(c,) for c in ['ALL', *categories]}),
    }


def signed_csv(path, signature, ds, fields, expected):
    raw = path.read_bytes()
    require(signature == dict(sha256=sha(raw), rows=len(expected), bytes=len(raw)),
            f'wrong signed table bytes or count: {path}')
    stream = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))
    columns = stream.fieldnames or ()
    require(len(set(columns)) == len(columns) and {'dataset', *fields} <= set(columns),
            f'invalid header: {path}')
    rows = list(stream)
    require(all(None not in row and None not in row.values() and row['dataset'] == ds for row in rows),
            f'malformed or foreign row: {path}')
    ids = {tuple(row[k] for k in fields) for row in rows}
    require(ids == expected and len(rows) == len(ids), f'incorrect key inventory: {path}')
    return rows


def reconcile(ds, query, scores, cuts, draws, raw, categories, signatures):
    native = st.rs.tables(ds, st.ARMS, query, scores, cuts, draws, raw, categories, SCREENS)
    st.rs.parent_check(ds, native['quality'])
    native['intervals'] = list(st.rs.comparisons(ds, st.ARMS, draws, FAMILIES))
    native['interactions'] = list(st.rs.higher_order(ds, st.ARMS, draws, TERMS.items(), 'interaction'))
    native['transfers'] = list(st.transitions(ds, query, scores, cuts.cuts, FAMILIES))
    for key, rows in native.items():
        require(sha(tabulate(rows)) == signatures[key]['sha256'], f'{ds}: signed {key} differs from replay')


def scope(arm):
    if arm in EXTERNAL:
        return 'external_map'
    if arm in DIRECT:
        return 'direct'
    if arm == 'D':
        return 'full'
    return 'single_host_192'


def inventory():
    parent = {r['id']: r for r in STUDY + INDUSTRIAL}
    p5 = {a: family for family, arms in (('patch', st.PATCH), ('dpp', st.DP),
                                        ('cell', st.CA), ('facility', ('FL_plain',))) for a in arms}
    for a in st.ARMS:
        prior = parent.get(a, {})
        grid = FROZEN_ARMS.get(a, {})
        yield dict(arm=a, source='original' if a in ALL else 'P5' if a in p5 else 'factor',
                   scope=scope(a), tokens={'direct': '', 'full': 576}.get(scope(a), 192),
                   family=p5.get(a) or prior.get('family') or grid.get('axis') or grid.get('role') or a,
                   **{k: grid.get(k, '') for k in ('role', 'axis', 'value', 'd', 'a', 'lam', 'b',
                                                  'c', 'strength')})


def criterion(left, right, relaxed=False):
    return int(float(left['micro_tp']) > float(right['micro_tp']) and
               float(left['fp']) <= float(right['fp']) + 9 * relaxed and
               float(left['auroc']) >= float(right['auroc']) - .005 * relaxed - EPS)


def comparisons(tables):
    quality = keyed(tables['quality'], 'arm')
    controls = quality['AP192']
    for spec in inventory():
        a = spec['arm']
        row = quality[a]
        yield dict(dataset=row['dataset'], **spec,
                   **{k: v for k, v in row.items() if k not in ('dataset', 'category', 'arm')},
                   **{f'AP192_delta_{k}': float(row[k]) - float(controls[k]) for k in MAIN},
                   dual=int(row['ST_passes']) * int(row['AN_passes']))


def paired_tables(tables):
    intervals = keyed(tables['intervals'], 'group', 'arm', 'reference', 'metric')
    transfers = keyed(tables['transfers'], 'group', 'arm', 'reference')
    rows = []
    for group, members in FAMILIES.items():
        for a, b in members:
            pair = (group, a, b)
            transfer = transfers[pair]
            row = dict(**transfer, arm_scope=scope(a), reference_scope=scope(b))
            for metric in st.rs.METRICS:
                estimate = intervals[(*pair, metric)]
                if metric in COUNTS:
                    require(float(estimate['delta']) ==
                            int(transfer[metric + '_plus']) - int(transfer[metric + '_minus']),
                            f'pair transfer mismatch: {a}/{b}/{metric}')
                row.update({f'{metric}_{k}': estimate[k] for k in PAIR_FIELDS})
            rows.append(row)
    effects = [dict(**r, **{f'arm_{i}': a for i, (a, _) in enumerate(TERMS[r['contrast']], 1)},
                    **{f'weight_{i}': w for i, (_, w) in enumerate(TERMS[r['contrast']], 1)})
               for r in tables['interactions']]
    grouped = {}
    for row in tables['intervals'] + effects:
        grouped.setdefault((row['group'], row['metric']), []).append(row)
    families = []
    for (group, metric), group_rows in grouped.items():
        reference = group_rows[0]
        validity = reference.get('joint_valid', reference['valid'])
        require(all(r['radius'] == reference['radius'] and
                    r.get('joint_valid', r['valid']) == validity and
                    int(r['family']) == len(group_rows) for r in group_rows),
                f'bad family: {group}/{metric}')
        families.append(dict(dataset=reference['dataset'], group=group, metric=metric,
                             pairs=len(group_rows), radius=reference['radius'], valid=validity,
                             joint_positive=sum(float(r['joint_low']) > 0 for r in group_rows),
                             joint_negative=sum(float(r['joint_high']) < 0 for r in group_rows)))
    return dict(pairs=rows, interactions=effects, families=families)


def product_tables(tables, categories, quality):
    local = keyed(tables['by_product'], 'category', 'arm')
    rows = []
    omit_rows = []
    for row in tables['by_product']:
        cat = row['category']
        ap = local[cat, 'AP192']
        rows.append(dict(**row, scope=scope(row['arm']),
                         **{f'AP192_delta_{k}': float(row[k]) - float(ap[k])
                            for k in ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_tp_at_05')},
                         AP192_strict=criterion(row, ap)))
    if len(categories) > 1:
        omitted = {a: 0 for a in st.ARMS}
        count_fields = (*COUNTS, 'normal', 'positive', 'micro')
        rank_metrics = ('auroc', 'ap')
        raw = {k: np.array([[float(local[c, a][k]) for a in st.ARMS] for c in categories])
               for k in (*count_fields, *rank_metrics)}
        for i, cat in enumerate(categories):
            retained = {k: np.delete(raw[k], i, axis=0) for k in raw}
            totals = {k: retained[k].sum(0) for k in count_fields}
            averages = {k: retained[k].mean(0) for k in rank_metrics}
            per_arm = {}
            for j, a in enumerate(st.ARMS):
                per_arm[a] = dict(dataset=quality[a]['dataset'], omitted=cat, arm=a,
                                  **{k: int(v[j]) for k, v in totals.items()},
                                  **{k: float(v[j]) for k, v in averages.items()})
            for a, row in per_arm.items():
                passed = criterion(row, per_arm['AP192'])
                omitted[a] += passed
                omit_rows.append(dict(**row, AP192_strict=passed))
        require(all(n == int(quality[a]['omitted_strict']) for a, n in omitted.items()),
                'leave-one-product count disagrees with signed quality')
    return rows, omit_rows


def mechanism_tables(tables, quality):
    for r in tables['coverage']:
        q = quality[r['arm']]
        k = 'micro_tp' if r['scope'] == 'micro' else 'tp'
        n = 'micro' if r['scope'] == 'micro' else 'positive'
        require(int(r['images']) == int(q[n]) and
                all(int(r[m]) == float(q[k + suffix]) for m, suffix in
                    (('tp_at192', ''), ('gain', '_plus'), ('loss', '_minus'))) and
                int(r['images']) >= int(r['hit']) >= int(r['all_cells']) >=
                int(r['retained_but_missed_at192']) and
                all(sum(int(r[f'{side}_{x}_at192']) for x in ('more', 'same', 'less')) ==
                    int(r[side]) for side in ('gain', 'loss')), 'coverage totals disagree')
    return dict(coverage=[dict(**r, arm_scope=scope(r['arm'])) for r in tables['coverage']],
                localization=tables['localization'], checks=tables['checks'])


def dataset_tables(ds, seal, seal_files):
    evidence = Evidence(ds, seal)
    for path, fingerprint in seal_files:
        evidence.record(path.stem + '_seal', path, fingerprint)
    base = {}
    for challenge in (False, True):
        q, x, cal_rec = evidence.stage('cal', challenge)
        t, y, _ = evidence.stage('test', challenge, cal_rec)
        base[challenge] = ((q, x), (t, y))
    matrices = {}
    for phase, wide, p5 in zip(('cal', 'test'), base[False], base[True], strict=True):
        q, x = wide
        require(q == p5[0] and np.array_equal(x[:, :len(ALL)], p5[1][:, :len(ALL)]),
                f'{ds}: original 64 scores or image order differ')
        matrices[phase] = (q, np.column_stack((x, p5[1][:, len(ALL):])))
    cuts = st.combine(ds, matrices['cal'])
    original = run_dir('cal-' + ds)
    original_receipt, signed = signed_json(original / 'accepted.json')
    evidence.record('original_cal_accepted', original / 'accepted.json', signed, check=False)
    evidence.record('original_cal_cuts', original / 'cuts.json', original_receipt['cuts_sha256'],
                    signed_by=original / 'accepted.json')
    prior = read_calibration(original / 'cuts.json')
    require(prior.arm_ids == ALL and all(cuts.cuts[c][a] == old
            for c, cutoff in prior.cuts.items() for a, old in cutoff.items()), 'original cutoffs drifted')
    cal, test = (_prepare(ds, phase, *matrices[phase], st.ARMS, None) for phase in ('cal', 'test'))
    require(not cal.ids & test.ids and not cal.groups & test.groups and
            cal.products.keys() == test.products.keys(), 'crossed split')
    evidence.mechanism_inputs(matrices['test'][0])
    tables, signatures, draws, products = evidence.assessment(cal, test, cuts)
    categories = list(test.products)
    reconcile(ds, *matrices['test'], cuts, draws, products, categories, signatures)
    comparison = list(comparisons(tables))
    quality = keyed(comparison, 'arm')
    by_product, omitted = product_tables(tables, categories, quality)
    output = dict(comparison=comparison, by_product=by_product, thresholds=tables['thresholds'],
                  **paired_tables(tables), **mechanism_tables(tables, quality),
                  receipts=evidence.rows)
    if omitted:
        output['leave_one_product'] = omitted
    return output


def cross_tables(results):
    books = {ds: keyed(results[ds]['comparison'], 'arm') for ds in DS}
    for spec in inventory():
        arm = spec['arm']
        quality = {ds: books[ds][arm] for ds in DS}
        selected = (*MAIN, *(f'AP192_delta_{k}' for k in MAIN),
                    'AP192_strict', 'AP192_passes', 'dual', 'cross_epsilon', 'omitted_strict')
        flags = ('AP192_strict', 'AP192_passes', 'dual')
        yield dict(**spec, **{f'{ds}_{k}': q.get(k, '') for ds, q in quality.items() for k in selected},
                   **{f'{k}_datasets': sum(int(q[k]) for q in quality.values()) for k in flags})


def write_tables(root, tables, verify):
    # Check the whole release before writing any member. Each new file is linked atomically.
    files = {}
    for name, rows in tables.items():
        path = root / (name + '.csv')
        raw = tabulate(rows)
        require(len(raw) <= LIMIT, f'{path}: public CSV exceeds {LIMIT} bytes')
        if verify or path.exists():
            require(path.is_file(), f'missing publication: {path}')
            file_hash(path, sha(raw))
        files[path] = (len(rows), raw)
    for path, (rows, raw) in files.items():
        if not verify and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=path.parent) as fp:
                fp.write(raw)
                fp.flush()
                try:
                    os.link(fp.name, path)
                except FileExistsError:
                    pass
        fingerprint = file_hash(path, sha(raw))
        print(path.relative_to(root), rows, len(raw), fingerprint, flush=True)


def publish(datasets, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only. Source runtime.sh first.')
    for ds in datasets:
        tag = st.NAME + ds
        require((R / 'control' / (tag + '-id')).is_file() and
                (run_dir(tag) / 'report' / 'accepted.json').is_file(), f'{ds}: P5 assessment not accepted')
    seal, seal_files = seal_chain()
    results = {ds: dataset_tables(ds, seal, seal_files) for ds in datasets}
    output = {'inventory': list(inventory())}
    for ds, tables in results.items():
        output.update({f'{ds}/{key}': rows for key, rows in tables.items()})
    if tuple(datasets) == DS:
        output['cross'] = list(cross_tables(results))
    write_tables(OUT, output, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DS, help='publish one dataset, or all three by default')
    parser.add_argument('--verify', action='store_true', help='read and verify existing published CSVs')
    opts = parser.parse_args()
    try:
        publish((opts.dataset,) if opts.dataset else DS, opts.verify)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'P5 publication: {error}\n')


if __name__ == '__main__':
    main()
