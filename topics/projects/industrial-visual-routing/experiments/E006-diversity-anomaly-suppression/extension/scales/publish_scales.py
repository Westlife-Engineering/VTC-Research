"""Publish P8 test tables from signed evidence, without replay or resampling."""

import argparse
from collections import Counter, defaultdict
import csv
import io
from itertools import product
import math
import os
import sys
from tempfile import NamedTemporaryFile

from analysis6 import keyed, tabulate
from common6 import DS, PLAN, ROOT, cohort, digest, hashfile, keyset, load, require, run_dir, sha
from statistics6 import read_calibration
import axes as a
import assess
from draw_run import __file__ as COORDINATOR
import grid as p4_grid
import route_statistics as rs
import scale_run as run

OUT = a.OUT / 'evaluation'
MAX_BYTES = 5_000_000
METRICS = assess.OBJECTIVES
RANK = ('auroc', 'ap')
SIDES = ('low', 'high')
CONTROLS = ('AP192', 'ST', 'AN', 'AnomalyDINO672')
SUBSETS = {'micro': 'micro_tp', 'normal': 'fp', 'positive': 'tp'}
NEAR_FIELDS = dict(zip(('close_005', 'close_01', 'close_02'), assess.NEAR, strict=True))
LEVEL_INDEX = {(r['axis'], str(r['index'])): r for r in a.levels()}
SPECS = {
    'quality': ('arm',),
    'by_product': ('category', 'arm'),
    'thresholds': ('category', 'arm'),
    'ranges': ('axis', 'metric'),
    'levels': ('axis', 'index', 'metric'),
    'scene': ('axis', 'metric', 'category'),
    'switch_gain': ('arm',),
    'switch_transfers': ('arm', 'side', 'subset'),
    'intervals': ('group', 'arm', 'metric'),
}
TOL = 2.e-12


def relative(path):
    return path.relative_to(ROOT).as_posix()


def num(value):
    n = float(value)
    require(math.isfinite(n), f'nonfinite value {value!r}')
    return n


def integer(value):
    n = num(value)
    require(n.is_integer(), f'noninteger value {value!r}')
    return int(n)


def near(left, right):
    return abs(num(left) - num(right)) <= TOL


def better(metric, delta):
    return delta < 0 if metric == 'fp' else delta > 0


def signed_csv(path, receipt, keys, expected, dataset=None):
    raw = path.read_bytes()
    require(receipt == dict(rows=len(expected), bytes=len(raw), sha256=sha(raw)),
            f'{path}: CSV bytes, SHA-256 or declared row count mismatch')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))
    header = reader.fieldnames or []
    require(len(header) == len(set(header)) and set(keys) <= set(header),
            f'{path}: invalid header')
    rows = {}
    for row in reader:
        require(None not in row and None not in row.values() and
                (dataset is None or row['dataset'] == dataset), f'{path}: malformed or foreign row')
        key = tuple(row[k] for k in keys)
        if len(keys) == 1:
            key = key[0]
        require(key not in rows, f'{path}: duplicate key {key}')
        rows[key] = row
    require(rows.keys() == expected, f'{path}: incomplete or unexpected key inventory')
    return rows


def accepted_seal(path):
    value = load(path)
    require(value['stamp'] == digest(value['spec']), f'{path}: unbound protocol')
    return value


class Protocol:
    def __init__(self):
        self.seal = accepted_seal(run.LOCK)
        self.stamp = self.seal['stamp']
        spec = self.seal['spec']
        self.study = spec['study']
        study = self.study
        parent = accepted_seal(run.freeze.LOCK)
        p4 = accepted_seal(run.p4.LOCK)
        require(study['parent'] == study['archive'] == parent['stamp'] == p4['spec']['parent'] and
                parent['spec']['plan'] == PLAN and parent['spec']['archive'] == run.freeze.BASE and
                parent['spec']['sources'] == run.freeze.file_hashes() and
                study['prior'] == p4['stamp'] and p4['spec']['sources'] == run.p4.inputs() and
                study['risk'] == hashfile(run.p4.g.RUN / 'risk/complete.json') and
                study['design'] == a.inventory() and study['sources'] ==
                {name: hashfile(a.DIR / name) for name in run.FILES} and
                (study['seed'], study['draws']) == (rs.SEED, rs.REPS) == (42, 2000) and
                spec['tables'] == run.write_tables(True), 'P8 protocol or locked source changed')
        self.gate_path = a.RUN / 'gates/accepted.json'
        self.gate = load(self.gate_path)
        self.gate_hash = hashfile(self.gate_path)
        splits = {run.tag(p, d) for p, d in run.SPLITS}
        require(self.gate['stamp'] == self.stamp and self.gate['sealed'] >= self.seal['frozen'] and
                self.gate['parts'].keys() == study['keys'].keys() == study['maps'].keys() == splits,
                'unbound gate bank')
        conditions = {(d, p, c) for p, d in run.SPLITS for c in cohort(d, p)[0]}
        self.conditions = signed_csv(a.OUT / 'conditions.csv', self.gate['table'],
                                     ('dataset', 'phase', 'category'), conditions)
        self.dev = self.stage('dev', 'KSDD2')
        dev_signature = self.dev[1]['dev']
        signed_csv(a.OUT / 'development.csv', dev_signature, ('arm',), set(a.ARMS), 'KSDD2')

    def stage(self, phase, ds):
        name = run.tag(phase, ds)
        where = run_dir(name)
        path = where / 'accepted.json'
        rec = load(path)
        cfg = load(where / 'config.json')
        gate_path = self.gate_path.parent / name / 'accepted.json'
        gate = load(gate_path)
        dependencies = run.dependencies(phase, ds)
        parents = {tag: hashfile(run_dir(tag) / 'accepted.json') for tag in dependencies}
        upstream_dir = run_dir(dependencies[0])
        upstream = load(upstream_dir / 'accepted.json')
        scope = dict(experiment=self.stamp, scope_name=name, receipts=parents, gates=self.gate_hash)
        bank, query = cohort(ds, phase)
        require(rec['name'] == cfg['tag'] == name and cfg['plan'] == PLAN and cfg['run'] == where.name and
                cfg['scope'] == scope and cfg['parents'] == [run_dir(tag).name for tag in dependencies] and
                rec['dataset'] == ds and rec['phase'] == phase and
                upstream['dataset'] == ds and upstream['phase'] == phase and upstream['run'] == upstream_dir.name and
                upstream['experiment'] == self.study['parent'] and tuple(upstream['arms']) == a.ext.COMBINED and
                rec['keys'] == gate['order'] == upstream['order'] == self.study['keys'][name] == keyset(query) and
                rec['stamp'] == gate['stamp'] == self.stamp and
                rec['sealed'] >= cfg['created'] >= self.gate['sealed'] >= gate['sealed'] >=
                self.seal['frozen'] and rec['rows'] == len(query) and
                rec['logical'] == len(query) * len(a.PATHS) and
                tuple(rec['arms']) == a.ARMS and rec['parents'] == parents and rec['gates'] == self.gate_hash,
                f'{name}: unbound replay receipt')
        require(hashfile(gate_path) == self.gate['parts'][name] and
                gate['files'].keys() == {'spread', 'states'} and
                all(hashfile(gate_path.with_name(k + '.npy')) == v for k, v in gate['files'].items()) and
                self.study['maps'][name] == hashfile(run.path_for(ds, phase) / 'receipt.json') and
                all(self.study['normal'][f'{ds}/{cat}'] ==
                    hashfile(run.AR / 'library' / f'{ds}-{cat}' / 'accepted.json') for cat in bank) and
                upstream['scores_sha256'] == hashfile(upstream_dir / 'scores.npy') and
                rec['scores'] == hashfile(where / 'scores.npy'), f'{name}: changed gate or score bytes')
        return path, rec, cfg


def draw_receipt(ds, protocol, cal_path, test_path, cut):
    name = assess.NAME + ds
    where = run_dir(name)
    path = where / 'accepted.json'
    rec = load(path)
    cfg_path = where / 'config.json'
    cfg = load(cfg_path)
    parents = (run.tag('cal', ds), run.tag('test', ds))
    version = rs.versioned(ds, a.ARMS, protocol.stamp, parents)
    version_hash = digest(version)
    products = sorted(cohort(ds, 'test')[0])
    pieces = rs.pieces(len(a.ARMS))
    require(rec['run'] == cfg['run'] == where.name and cfg['tag'] == name and cfg['plan'] == PLAN and
            cfg['parents'] == [cal_path.parent.name, test_path.parent.name] and
            rec['registered'] == hashfile(cfg_path) and
            cfg['scope'] == dict(design=version, coordinator=hashfile(COORDINATOR)) and
            rec['config'] == version and rec['categories'] == products and
            rec['inputs'] == cut.input_sha256 and rec['thresholds'] == cut.digest and
            rec['batches'].keys() == {str(x) for x, _ in pieces},
            f'{ds}: unbound draw receipt')
    for begin, end in pieces:
        batch_path = where / 'batches' / f'{begin:05}' / 'accepted.json'
        batch = load(batch_path)
        require(rec['batches'][str(begin)] == hashfile(batch_path) and
                batch['key'] == digest([version_hash, begin, end, *a.ARMS[begin:end]]) and
                batch['shape'] == [len(METRICS), rs.REPS + 1, end - begin] and
                batch['arrays'].keys() == {'draws', 'summary'} and
                all(hashfile(batch_path.with_name(f'{k}.npy')) == h for k, h in batch['arrays'].items()),
                f'{ds}: changed draw batch {begin}')
    return path, rec


def expected_keys(categories):
    arm_categories = set(product(categories, a.ARMS))
    return dict(quality=set(a.ARMS), by_product=arm_categories, thresholds=arm_categories,
                ranges=set(product(a.AXES, METRICS)), levels={(*key, m) for key in LEVEL_INDEX for m in METRICS},
                scene=set(product(a.AXES, RANK, categories)), switch_gain=set(a.PATHS),
                switch_transfers=set(product(a.PATHS, SIDES, SUBSETS)),
                intervals=set(product((*CONTROLS, *SIDES), a.PATHS, METRICS)))


class Evidence:
    def __init__(self, ds, protocol):
        self.ds = ds
        cal_path, cal, cal_cfg = protocol.stage('cal', ds)
        test_path, test, test_cfg = protocol.stage('test', ds)
        cut_path = cal_path.with_name('cuts.json')
        self.cut = read_calibration(cut_path)
        self.categories = tuple(sorted(cohort(ds, 'test')[0]))
        require(cal['cuts'] == test['cuts'] == hashfile(cut_path) and
                self.cut.arm_ids == a.ARMS and self.cut.dataset == ds and not self.cut.missing and
                set(self.cut.cuts) == set(self.categories) and
                cal['thresholds'] == len(self.cut.rows) == len(a.ARMS) * len(self.categories) and
                test_cfg['created'] >= cal['sealed'] and cal_cfg['created'] >= protocol.dev[1]['sealed'],
                f'{ds}: unbound calibration or replay order')
        draw_path, draws = draw_receipt(ds, protocol, cal_path, test_path, self.cut)
        report_path = draw_path.parent / 'report/accepted.json'
        report = load(report_path)
        draw_hash = hashfile(draw_path)
        require(report['stamp'] == protocol.stamp and report['source'] == draw_hash and
                report['sealed'] >= draws['sealed'] >= test['sealed'] and
                report['files'].keys() == SPECS.keys(), f'{ds}: unbound report receipt')
        self.tables = {}
        self.sources = []
        expected = expected_keys(self.categories)
        for name, keys in SPECS.items():
            path = report_path.with_name(name + '.csv')
            signature = report['files'][name]
            self.tables[name] = signed_csv(path, signature, keys, expected[name], ds)
            self.sources.append(dict(dataset=ds, table=name, key='+'.join(keys), path=relative(path),
                                     **signature, receipt=relative(report_path),
                                     receipt_sha256=hashfile(report_path)))
        self.sources.append(dict(dataset=ds, table='conditions', key='dataset+phase+category',
                                 path=relative(a.OUT / 'conditions.csv'), **protocol.gate['table'],
                                 receipt=relative(protocol.gate_path), receipt_sha256=protocol.gate_hash))
        self.receipts = [dict(dataset=ds, protocol=protocol.stamp, role=k, path=relative(p), sha256=hashfile(p))
                         for k, p in (('protocol', run.LOCK), ('conditions', protocol.gate_path),
                                      ('development', protocol.dev[0]), ('calibration', cal_path),
                                      ('cuts', cut_path), ('test', test_path),
                                      ('draws', draw_path), ('report', report_path))]
        self.conditions = [protocol.conditions[ds, p, cat] for p, cat in product(('cal', 'test'), self.categories)]
        for phase, rec in (('cal', cal), ('test', test)):
            require(sum(integer(r['images']) for r in self.conditions if r['phase'] == phase) == rec['rows'],
                    f'{ds}: {phase} gate denominator mismatch')
        require(tabulate(list(self.cut.rows)) == tabulate(list(self.tables['thresholds'].values())),
                f'{ds}: report thresholds differ from signed cuts')


def axis_tables(tables):
    quality, rank, ranges = (tables[n] for n in ('quality', 'by_product', 'ranges'))
    range_rows, levels, scenes = [], [], []
    for (axis, metric), row in ranges.items():
        domain = a.KINDS[axis]
        prefix = dict(primary=int(axis in a.PRIMARY), domain=domain)
        ordered = []
        radius = num(row['radius'])
        require(radius >= 0 and integer(row['n_levels']) == len(a.AXES[axis]) and
                row['component'] == a.PART[axis] and row['background'] == a.WITNESS.get(axis, ''),
                f'{axis}/{metric}: bad range metadata')
        for i, (value, arm) in enumerate(a.AXES[axis].items()):
            level = tables['levels'][axis, str(i), metric]
            score = num(level['score'])
            regret = num(level['regret'])
            require(level['arm'] == arm and level['value'] == str(value) and
                    level['component'] == row['component'] and level['background'] == row['background'] and
                    near(score, quality[arm][metric]) and
                    near(regret, (score - num(row['best_value'])) if metric == 'fp' else num(row['best_value']) - score) and
                    near(level['joint_min'], regret - radius) and near(level['joint_max'], regret + radius),
                    f'{axis}/{metric}/{arm}: score or axis interval mismatch')
            ordered.append(level)
            levels.append(dict(level, **prefix, source=LEVEL_INDEX[axis, str(i)]['source']))
        chosen = next((v for v in ordered if v['arm'] == row['best']), None)
        require(chosen and chosen['value'] == row['best_level'] and near(chosen['score'], row['best_value']) and
                min(num(v['regret']) for v in ordered) >= -TOL and
                near(row['range'], max(num(v['regret']) for v in ordered)) and
                near(row['range_lower'], max(0, num(row['range']) - radius)),
                f'{axis}/{metric}: peak or range mismatch')
        result = dict(row, **prefix)
        for field, width in NEAR_FIELDS.items():
            members = [v['value'] for v in ordered if num(v['regret']) <= width + 1.e-14] if metric in RANK else []
            if metric in RANK:
                require(integer(row[field]) == len(members), f'{axis}/{metric}: near-peak count {field}')
            result[field + '_levels'] = '|'.join(members)
        range_rows.append(result)
    for (axis, metric, category), row in tables['scene'].items():
        values = {str(v): arm for v, arm in a.AXES[axis].items()}
        perfect, fixed = values[row['peak']], values[row['global_level']]
        chosen = row['selected_without_product']
        require(row['global_level'] == ranges[axis, metric]['best_level'] and
                near(row['best'], rank[category, perfect][metric]) and
                near(row['global_score'], rank[category, fixed][metric]) and
                (chosen == row['score_without_product'] == '' if not ranges[axis, metric]['heldout_other']
                 else near(row['score_without_product'], rank[category, values[chosen]][metric])),
                f'{axis}/{metric}/{category}: product choice mismatch')
        scenes.append(dict(row, primary=int(axis in a.PRIMARY)))
    return range_rows, levels, scenes


def p4_overlap(rule):
    if rule['gate'] != 'risk':
        return dict(p4_arm='', p4_group='')
    name = p4_grid.NAMES.get((rule['low_arm'], rule['high_arm']), '')
    return dict(p4_arm=name, p4_group=p4_grid.PROBES[name]['group'] if name else '')


def gate_rows(rows):
    out = []
    for row in rows:
        n, risk, spread, both = (integer(row[k]) for k in ('images', 'risk_high', 'spread_high', 'both'))
        require(0 <= both <= min(risk, spread) and risk + spread - both <= n and n > 0,
                'inconsistent gate counts')
        out.append(dict(row, risk_low=n - risk, spread_low=n - spread, risk_only=risk - both,
                        spread_only=spread - both, neither=n - risk - spread + both))
    return out


def interval_values(row, reference, point, baseline):
    metric = row['metric']
    delta, lo, hi, radius, joint_lo, joint_hi = (num(row[k]) for k in
        ('delta', 'low', 'high', 'radius', 'joint_low', 'joint_high'))
    require(row['reference'] == reference and integer(row['family']) == len(a.PATHS) and
            integer(row['valid']) == integer(row['joint_valid']) == rs.REPS and radius >= 0 and lo <= hi and
            near(delta, num(point[metric]) - num(baseline[metric])) and
            near(joint_lo, delta - radius) and near(joint_hi, delta + radius),
            f"{row['dataset']}/{row['group']}/{row['arm']}/{metric}: invalid family interval")
    sign = int(joint_lo > 0) - int(joint_hi < 0)
    return delta, sign


def switch_tables(ds, tables, conditions):
    quality, gain, transfers, intervals = (tables[k] for k in ('quality', 'switch_gain', 'switch_transfers', 'intervals'))
    gate_counts = {gate: {side: sum(integer(r[f'{gate}_{side}']) for r in conditions if r['phase'] == 'test')
                          for side in SIDES} for gate in a.GATES}
    switches, endpoints, references, families = [], [], [], {}
    screens = ('strict_both', 'strict_AP192')
    grouped = defaultdict(list)
    for arm, rule in a.SWITCHES.items():
        point = quality[arm]
        row = gain[arm]
        require(all(row[k] == str(v) for k, v in rule.items()), f'{ds}/{arm}: mismatched route')
        strict = True
        for family in (*SIDES, *CONTROLS):
            ref = rule[family + '_arm'] if family in SIDES else family
            baseline = quality[ref]
            comp = dict(dataset=ds, arm=arm, axis=rule['axis'], gate=rule['gate'], reference=ref)
            comp['side' if family in SIDES else 'group'] = family
            for metric in METRICS:
                interval = intervals[family, arm, metric]
                delta, sign = interval_values(interval, ref, point, baseline)
                joint = families.setdefault((family, metric), dict(dataset=ds, group=family, metric=metric,
                    family_size=interval['family'], joint_valid=interval['joint_valid'], radius=interval['radius'],
                    point_positive=0, point_negative=0, point_zero=0,
                    joint_positive=0, joint_negative=0, joint_includes_zero=0))
                require(joint['radius'] == interval['radius'], f'{ds}/{family}/{metric}: inconsistent family radius')
                joint['point_positive' if delta > 0 else 'point_negative' if delta < 0 else 'point_zero'] += 1
                joint['joint_positive' if sign > 0 else 'joint_negative' if sign < 0 else 'joint_includes_zero'] += 1
                comp[metric + '_delta'] = interval['delta']
                comp[metric + '_joint_sign'] = sign
                if family in SIDES:
                    for bound in ('joint_low', 'joint_high'):
                        comp[f'{metric}_{bound}'] = interval[bound]
            if family in SIDES:
                for subset, metric in SUBSETS.items():
                    trans = transfers[arm, family, subset]
                    plus, minus, net = (integer(trans[k]) for k in ('positive_change', 'negative_change', 'net'))
                    p, q, total = (integer(v) for v in (point[metric], baseline[metric], point[subset]))
                    require(trans['reference'] == ref and 0 <= plus <= min(p, total - q) and
                            0 <= minus <= min(q, total - p) and net == plus - minus == p - q,
                            f'{ds}/{arm}/{family}/{subset}: invalid paired alarm counts')
                    comp.update({f'{subset}_plus': plus, f'{subset}_minus': minus, f'{subset}_net': net})
                strict &= (integer(point['micro_tp']) > integer(baseline['micro_tp']) and
                           integer(point['fp']) <= integer(baseline['fp']) and
                           num(point['auroc']) >= num(baseline['auroc']) - 4 * sys.float_info.epsilon)
                endpoints.append(comp)
            else:
                references.append(comp)
        require(integer(row['strict_both']) == int(strict) and
                row['strict_AP192'] == point['AP192_strict'], f'{ds}/{arm}: inconsistent strict screens')
        for metric in METRICS:
            lo, hi = (num(quality[rule[s + '_arm']][metric]) for s in SIDES)
            target = min(lo, hi) if metric == 'fp' else max(lo, hi)
            require(near(row[metric + '_vs_better_endpoint'], num(point[metric]) - target),
                    f'{ds}/{arm}/{metric}: better endpoint mismatch')
        result = dict(row, **p4_overlap(rule), **{m: point[m] for m in METRICS},
                      n_low=gate_counts[rule['gate']]['low'], n_high=gate_counts[rule['gate']]['high'])
        switches.append(result)
        for axis, gate in (('all', 'all'), ('all', rule['gate']), (rule['axis'], rule['gate'])):
            grouped[axis, gate].append(result)
    summaries = []
    for (axis, gate), rows in grouped.items():
        summary = dict(dataset=ds, axis=axis, gate=gate, n=len(rows), p4_overlap_n=sum(bool(r['p4_arm']) for r in rows),
                       **{f'{k}_n': sum(integer(r[k]) for r in rows) for k in screens})
        for m in METRICS:
            summary[m + '_better_than_both_n'] = sum(better(m, num(r[m + '_vs_better_endpoint'])) for r in rows)
        summaries.append(summary)
    return switches, endpoints, references, list(families.values()), summaries


def dataset_tables(source):
    raw = source.tables
    conditions = gate_rows(source.conditions)
    ranges, levels, scene = axis_tables(raw)
    switches, endpoints, refs, families, switches_summary = switch_tables(source.ds, raw, conditions)
    return dict(quality=list(raw['quality'].values()), conditions=conditions, axis_ranges=ranges,
                axis_levels=levels, axis_products=scene, switches=switches, endpoint_comparisons=endpoints,
                reference_comparisons=refs, switch_families=families, switch_summary=switches_summary,
                source_tables=source.sources, run_receipts=source.receipts)


def cross_tables(datasets):
    axes = {ds: keyed(datasets[ds]['axis_ranges'], 'axis', 'metric') for ds in DS}
    routes = {ds: keyed(datasets[ds]['switches'], 'arm') for ds in DS}
    cross_axes, cross_switches = [], []
    axis_fields = ('best', 'best_level', 'best_value', 'range', 'radius', 'range_lower', 'close_005_levels',
                   'close_01_levels', 'close_02_levels', 'oracle_gap', 'heldout_gap')
    for axis, metric in axes[DS[0]]:
        cross_axes.append(dict(axis=axis, metric=metric, primary=int(axis in a.PRIMARY), component=a.PART[axis],
                               **{f'{ds}_{k}': axes[ds][axis, metric][k] for ds in DS for k in axis_fields}))
    grouped = defaultdict(list)
    screens = ('strict_both', 'strict_AP192')
    switch_fields = (*screens, *(m + '_vs_better_endpoint' for m in METRICS))
    for arm, spec in a.SWITCHES.items():
        fields = {f'{ds}_{k}': routes[ds][arm][k] for ds in DS for k in switch_fields}
        repeated = {f'{k}_datasets': sum(integer(routes[ds][arm][k]) for ds in DS) for k in screens}
        row = dict(spec, **p4_overlap(spec), **fields, **repeated)
        cross_switches.append(row)
        for axis, gate in (('all', 'all'), ('all', spec['gate']), (spec['axis'], spec['gate'])):
            grouped[axis, gate].append(row)
    summary = []
    for (axis, gate), rows in grouped.items():
        rec = dict(axis=axis, gate=gate, n=len(rows), p4_overlap_n=sum(bool(r['p4_arm']) for r in rows))
        for k in screens:
            recurrence = Counter(r[k + '_datasets'] for r in rows)
            rec.update({f'{k}_{n}_datasets_n': recurrence[n] for n in range(len(DS) + 1)})
            rec.update({f'{ds}_{k}_n': sum(integer(r[f'{ds}_{k}']) for r in rows) for ds in DS})
        summary.append(rec)
    return dict(cross_axes=cross_axes, cross_switches=cross_switches, cross_summary=summary,
                cross_families=[r for ds in DS for r in datasets[ds]['switch_families']])


def write_tables(tables, verify):
    # Preflight every requested dataset and the combined tables before any file is placed.
    encoded = {path: tabulate(rows) for path, rows in tables.items()}
    for path, raw in encoded.items():
        require(len(raw) <= MAX_BYTES, f'{path}: exceeds {MAX_BYTES} bytes')
        if verify or path.exists():
            require(path.is_file() and hashfile(path) == sha(raw), f'{path}: missing or changed published CSV')
    for path, raw in encoded.items():
        checksum = sha(raw)
        if not verify and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.') as temp:
                temp.write(raw)
                temp.flush()
                os.fsync(temp.fileno())
                try:
                    os.link(temp.name, path)
                except FileExistsError:
                    pass
        if not verify:
            require(hashfile(path) == checksum, f'{path}: published bytes differ')
        print(relative(path), len(tables[path]), len(raw), checksum, flush=True)


def publish(datasets, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only. Source runtime.sh first.')
    protocol = Protocol()
    results = {ds: dataset_tables(Evidence(ds, protocol)) for ds in datasets}
    shared = dict(axis_inventory=a.levels(), switch_inventory=[dict(v, **p4_overlap(v)) for v in a.ALIASES])
    if tuple(datasets) == DS:
        shared.update(cross_tables(results))
    target = {OUT / (k + '.csv'): v for k, v in shared.items()}
    target.update({OUT / ds / (k + '.csv'): v for ds, tables in results.items() for k, v in tables.items()})
    write_tables(target, verify)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', choices=DS, action='append', help='repeat for selected datasets, defaults to all three')
    cli.add_argument('--verify', action='store_true', help='regenerate in memory and compare files without writing')
    options = cli.parse_args()
    selected = tuple(ds for ds in DS if options.dataset is None or ds in options.dataset)
    publish(selected, options.verify)


if __name__ == '__main__':
    main()
