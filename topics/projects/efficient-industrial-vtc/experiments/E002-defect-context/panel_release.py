"""Publish compact E002 contrast tables from pinned, independently verified aggregate analyses."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ivt.spec import put, sha
from diagnostics import exhibit as ex
from diagnostics.exhibit import check, subset, Tables
from diagnostics.primary_summary import interval_status


ROSTER = ['uniform', 'visionselector', 's0']
SHARED = ('cohort_sha256', 'split', 'selectors', 'divisors', 'intervention_seeds', 'pairs', 'views', 'pieces',
          'questions', 'frozen_pairs', 'threshold', 'band', 'bootstrap_draws', 'bootstrap_seed')
PINNED = {'divisors': [3, 8], 'intervention_seeds': [42, 43, 44], 'selectors': ROSTER,
          'threshold': -0.8750000298023224, 'band': 0., 'bootstrap_draws': 2000, 'bootstrap_seed': 42}
KEY = ('selector', 'k', 'comparison', 'visibility', 'area', 'kind', 'contrast', 'contrast_role',
       'subset', 'phase', 'treated_rows', 'swaps', 'terms')
SHAPE = ('eligible', 'first_n', 'sensitivity_n', 'n', 'missing_initial', 'missing_replay')
STRICT = ('arms_strict_correct', 'arms_strict_valid', 'wrong_to_right_strict', 'right_to_wrong_strict',
          'both_right_strict', 'both_wrong_strict', 'retention_strict', 'recovery_strict')
BINARY = ('arms_s', 'arms_s_minus_tau', 'arms_tau_alarm', 'new_yes_tau', 'removed_yes_tau',
          'both_yes_tau', 'neither_yes_tau', 'arms_zero_alarm', 'arms_tolerant_valid', 'arms_tolerant_correct',
          'wrong_to_right_tolerant', 'right_to_wrong_tolerant')
EXPECTED = {'defect-add': 1, 'defect-remove': -1, 'factorial-near1': 1, 'factorial-near2': 1,
            'background-remove': 1, 'background-reverse': -1, 'background-full-remove': 1,
            'background-short-add': -1}


def pinned(path, expected):
    check(sha(path) == expected, f'Unverified source {path}')
    return json.loads(path.read_bytes())


def check_files(root, files):
    for name, meta in files.items():
        check(name == Path(name).name and (root/name).stat().st_size == meta['bytes']
              and sha(root/name) == meta['sha256'], f'Unverified source table {name}')


def rows(root, manifest, table):
    count = 0
    parts = [f for f in sorted(manifest['files']) if re.fullmatch(rf'{table}-[0-9]+\.csv', f)]
    for part in parts:
        with (root/part).open(newline='', encoding='utf8') as stream:
            for row in csv.DictReader(stream):
                count += 1
                yield row
    check(count == manifest['rows'].get(table, 0), f'Wrong number of {table} rows')


def metric(row, field, sign=None):
    fields = (field, field + '_lo', field + '_hi', field + '_macro')
    result = subset(row, fields)
    mean, low, high, _ = (row[c] for c in fields)
    check(bool(low) == bool(high) and (not low or float(low) <= float(high)), 'Broken interval')
    if sign:
        result['direction'] = interval_status([float(low), float(high)] if low else None, sign)
    if mean:
        check(math.isfinite(float(mean)) and int(row['n']) > 0, 'No finite paired mean')
    return result


def contrast(row):
    check(int(row['k']) * int(row['divisor']) == 576, 'Changed budget')
    n = int(row['n'])
    first = int(row['first_n'])
    check(0 <= n <= first <= int(row['eligible']) and int(row['missing_initial']) == 0
          and int(row['missing_replay']) == 0, 'Incomplete first readout or required replay')
    check(n == (first if row['phase'] == 'first' else int(row['sensitivity_n'])), 'Unstable denominator')
    care = row['contrast_role'] in ('matched', 'interaction', 'context-with-defect')
    sign = EXPECTED.get(row['comparison']) if care and row['visibility'] == 'visible' else None
    data = subset(row, KEY + SHAPE + STRICT)
    data.update(metric(row, 'correct_strict'))
    if n:
        weights = [entry[1] for entry in json.loads(row['terms'])]
        readings = json.loads(row['arms_strict_correct'])
        estimate = sum(w*p for w, p in zip(weights, readings, strict=True))
        check(abs(estimate - float(row['correct_strict'])) < 1e-8, 'Contrast changed')
        if len(weights) == 2:
            gained, lost = (float(row[k]) for k in ('wrong_to_right_strict', 'right_to_wrong_strict'))
            check(abs((gained-lost)/n - estimate) < 1e-8, 'Unaligned strict transitions')
    if row['kind'] == 'binary':
        data.update(subset(row, BINARY))
        for field in ('s', 'alarm_tau', 'alarm_zero', 'correct_tolerant'):
            data.update(metric(row, field))
        gate = ''
        if (row['comparison'], row['visibility'], row['area'], row['subset'], row['phase']) == (
                'full-vs-original', 'normal', 'all', 'available', 'first'):
            gate = alarm_check(row['alarm_tau_lo'], row['alarm_tau_hi'])
        data['alarm_check'] = gate
        if n and len(weights) == 2:
            gains, losses = float(row['new_yes_tau']), float(row['removed_yes_tau'])
            check(abs((gains-losses)/n - float(row['alarm_tau'])) < 1e-8, 'Unaligned alarm changes')
    else:
        data.update(metric(row, 'margin'))
        data['arms_margin'] = row['arms_margin']
        data['expected_sign'] = sign
        data['direction'] = metric(row, 'correct_strict', sign).get('direction')
    return data


def alarm_check(low, high):
    if not low or not high or float(high) - float(low) <= 1e-10:
        return 'undetermined'
    if float(high) <= .02 + 1e-10:
        return 'within'
    return 'above' if float(low) > .02 + 1e-10 else 'undetermined'


def check_roster(source, questions, counts):
    # Replay headers count each question once, including kinds absent from one side.
    kinds = {'binary', 'type', 'location'}
    check(sum(questions.values()) == source['questions'] and all(
        side in ('visible', 'normal') and kind in kinds and 0 < n <= source['pairs']
        for (side, kind), n in questions.items()) and all(
        questions.get((side, 'binary')) == source['pairs'] for side in ('visible', 'normal')),
        'Incorrect baseline roster')
    expected = {(h, k, side, task): n for (side, task), n in questions.items()
                for h in ROSTER for k in ('192', '72')}
    check(counts == expected, 'Baseline cells disagree with the replay question roster')


def panel(out, directory, evidence, disjoint):
    questions, counts = {}, {}
    for table in ('coverage', 'replays', 'balance', 'common-coverage'):
        for row in rows(directory, evidence, table):
            if table == 'replays':
                check(int(row['planned_paths']) == int(row['initial_paths'])
                      and int(row['missing_required_paths']) == 0, 'Incomplete replay accounting')
                key = row['visibility'], row['kind']
                check(key not in questions, 'Duplicate replay stratum')
                questions[key] = int(row['questions'])
            if table == 'coverage':
                check(int(row['eligible']) == int(row['observed_all_questions'])
                      and int(row['planned']) == int(row['n']), 'Incomplete editing roster')
            if not disjoint and (table != 'common-coverage' or row['comparison'] not in ex.CONTEXT):
                out.add(table, row)
    seen = set()
    for table in ('baseline', 'effects', 'length', 'tight', 'tight-common'):
        for r in rows(directory, evidence, table):
            if r['comparison'] in ex.CONTEXT:
                continue
            main = r['area'] == 'all' and r['subset'] == 'available' and r['phase'] == 'first'
            if disjoint and (not main or r['contrast_role'] not in ('baseline', 'matched', 'interaction',
                                                                      'context-with-defect')):
                continue
            if not main and r['contrast_role'] not in ('baseline', 'matched', 'interaction', 'context-with-defect'):
                continue
            if not main and table != 'tight-common' and r['contrast_role'] == 'baseline' and r['subset'] != 'available':
                continue
            # Keep strata that differ across seeds or exact-matching cells distinct.
            key = tuple(r[k] for k in KEY + ('by_seed', 'factor_d', 'factor_c'))
            check(key not in seen, f'Duplicate contrast {key}')
            seen.add(key)
            name = 'baseline' if table == 'baseline' and main else 'effects' if main else 'sensitivity'
            if name == 'baseline':
                group = r['selector'], r['k'], r['visibility'], r['kind']
                check(group not in counts, 'Duplicate baseline group')
                counts[group] = int(r['n'])
            name += '-alarm' if r['kind'] == 'binary' else '-qa'
            data = contrast(r)
            data.update(subset(r, ('by_seed', 'factor_d', 'factor_c')))
            out.add(name, data)
    check_roster(evidence['sources'][0], questions, counts)


def joint_row(row, sample):
    count = sample['n']
    check(count == sample['pieces'] == row['eligible'] and not row['missing_initial']
          and not row['missing_replay_n'], 'Incomplete joint arm')
    arms = [sample['arms'][a] for a, _ in row['terms']]
    measure = sample['both_correct_effect']
    both = [a['both_correct'] for a in arms]
    for arm in arms:
        check(abs(sum(arm[k] for k in ('both_correct', 'type_only', 'location_only', 'both_wrong'))-1) < 1e-8,
              'Joint partition differs from the eligible population')
    check(abs(sum(x*t[1] for x, t in zip(both, row['terms'], strict=True))-measure['mean']) < 1e-8,
          'Bad joint effect')
    moves = sample.get('transitions', {})
    if len(both) == 2:
        check(abs(moves['wrong_to_right'] - moves['right_to_wrong'] - count*measure['mean']) < 1e-7,
              'Unpaired joint transition')
    info = subset(row, ('selector', 'visibility', 'comparison', 'contrast', 'terms', 'scope', 'sensitivity_n'))
    info.update(k=576//row['divisor'], n=count, both_correct=both, delta=measure['mean'],
                macro=measure['class_macro'], lo=(measure['ci95'] or [None])[0],
                hi=(measure['ci95'] or [None])[-1], gained=moves.get('wrong_to_right'),
                lost=moves.get('right_to_wrong'))
    info.update({k:[a[k] for a in arms] for k in ('type_only', 'location_only', 'both_wrong')})
    return info


def joint(out, root, proof, source, manifest):
    e = pinned(root/'evidence.json', proof)
    stats = pinned(root/'summary.json', e['summary_sha256'])
    check(e['effects_evidence_sha256'] == source['evidence_sha256'] and e['cohort'] == source['cohort_sha256']
          and e['runs_sha256'] == manifest['runs_sha256'] and e['calibration'] == manifest['calibration_sha256']
          and e['wrapper_sha256'] == manifest['wrapper_sha256'] and e['images'] == source['views']
          and e['scope'] == stats['scope'] and e['sealed'] == (source['split'] != 'design')
          and bool(e['prelock']) == e['sealed'] and e['scope'] in ('all', 'quick')
          and (e['scope'] != 'all' or source['pairs'] == source['frozen_pairs'])
          and stats['schema'] == 'e002-automatic-type-location-joint-v1'
          and subset(stats, SHARED) == subset(source, SHARED), 'Wrong joint evidence')
    check(set(stats['files']) == {'coverage.jsonl', 'contrasts.jsonl.gz'}, 'Incomplete joint files')
    check_files(root, stats['files'])
    for row in ex.records(root, 'coverage'):
        if row['area'] == 'all':
            out.add('joint-coverage', row)
    with gzip.open(root/'contrasts.jsonl.gz', 'rt', encoding='utf8') as stream:
        for raw in stream:
            r = json.loads(raw)
            if r['subset'] != 'available' or r['area'] != 'all' or not ex.select(r):
                continue
            if r['comparison'] in ex.CONTEXT and r['contrast_role'] != 'dose-endpoint':
                continue
            if r['first']['n']:
                out.add('joint', joint_row(r, r['first']))
            else:
                check(not r['eligible'], 'Missing joint readouts')
    return e


def export(tables, expected, dest, joint_root=None, joint_sha=None):
    m = pinned(tables/'manifest.json', expected)
    check(m['schema'] == 'e002-exhibit-v1' and m['script_sha256'] == sha(Path(ex.__file__)),
          'Unverified exhibit version')
    source = m['sources'][0]
    disjoint = source['method'] == 'disjoint'
    methods = [r['method'] for r in m['sources']]
    check(methods == (['disjoint'] if disjoint else ['effects', 'matchcheck'])
          and bool(joint_root) == bool(joint_sha) == (not disjoint), 'Missing or extra analyzer')
    check(all(subset(s, SHARED) == subset(source, SHARED) for s in m['sources'])
          and subset(source, PINNED) == PINNED, 'Different or unexpected comparison protocol')
    check_files(tables, m['files'])
    check(not dest.exists(), 'New destination required')
    with TemporaryDirectory(dir=dest.parent) as folder:
        temp = Path(folder)/'release'
        out = Tables(temp)
        try:
            panel(out, tables, m, disjoint)
            e = joint(out, joint_root, joint_sha, source, m) if not disjoint else {}
        finally:
            out.finish()
        evidence = dict(schema='e002-panel-tables-v1', provenance='local-measurement', disjoint=disjoint,
                        scope=e.get('scope', 'all'), prelock_sha256=e.get('prelock'), **subset(source, SHARED),
                        runs_sha256=m['runs_sha256'], calibration_sha256=m['calibration_sha256'],
                        interventions=[r['evidence_sha256'] for r in m['sources']], exhibit_sha256=expected,
                        joint_sha256=joint_sha, files=out.files, rows=out.rows, script_sha256=sha(Path(__file__)))
        put(temp/'summary.json', evidence)
        temp.rename(dest)
    print(sha(dest/'summary.json'), out.rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tables', 'output', 'joint'):
        parser.add_argument('--'+name, type=Path, required=name != 'joint')
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--joint-sha256')
    args = parser.parse_args()
    export(args.tables, args.sha256, args.output, args.joint, args.joint_sha256)
