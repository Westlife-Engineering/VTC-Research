"""Compact, auditable E002 effect tables from the two independent receipt passes."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path

from ivt.spec import read, sha, stable

from .effects import CONTEXT, EXACT_ONLY, SCHEMA as EFFECTS_SCHEMA
from .matchcheck import SCHEMA as MATCH_SCHEMA


CHUNK_BYTES = 880_000
REQUIRED = {
    'effects': {'baseline-cases.jsonl.gz', 'baseline.jsonl', 'coverage.jsonl', 'directions.jsonl',
                'effects.jsonl', 'matching.jsonl', 'replay-details.jsonl.gz', 'replays.jsonl'},
    'matchcheck': {'common-effects.jsonl', 'coverage.jsonl', 'effects.jsonl', 'imbalance.jsonl'},
}
STRATA = ('selector', 'divisor', 'comparison', 'visibility', 'area')
CONTRAST = ('kind', 'contrast', 'contrast_role')
RULES = ('strict', 'tolerant', 'tau', 'zero')
METRICS = ('margin', 's', *(f'{prefix}_{rule}' for prefix in ('correct', 'alarm') for rule in RULES))
CORE = {'baseline', 'matched', 'interaction', 'dose-vs-control', 'dose-endpoint'}


def check(test, what):
    if not test:
        raise ValueError(what)


def subset(record, fields):
    return {key: record[key] for key in fields}


def verify(root, expected, method):
    evidence = root/'evidence.json'
    check(sha(evidence) == expected, f'Wrong evidence at {root}')
    data = read(evidence)
    check(data['analysis'] == method, f'Wrong analysis at {root}')
    summary = root/'summary.json'
    fingerprint = sha(summary)
    check(fingerprint == data['summary_sha256'] and
          data['effects'] == (fingerprint if method == 'effects' else None), 'Summary hash mismatch')
    report = read(summary)
    shape = 'effects' if method == 'disjoint' else method
    schema = MATCH_SCHEMA if shape == 'matchcheck' else EFFECTS_SCHEMA
    check(report['schema'] == schema and report['cohort_sha256'] == data['cohort']
          and report['selectors'] == data['selectors'] and report['views'] == 2*report['pairs']
          and (report['views'] <= data['images'] if method == 'disjoint' else report['views'] == data['images']),
          'Cohort mismatch')
    check(set(report['files']) == REQUIRED[shape], 'Incomplete analysis file list')
    for name, spec in report['files'].items():
        f = root/name
        check(f.stat().st_size == spec['bytes'] and sha(f) == spec['sha256'], f'Corrupt {f}')
    fields = ('schema', 'pairs', 'views', 'pieces', 'frozen_pairs', 'questions', 'split', 'cohort_sha256',
              'divisors', 'threshold', 'band', 'bootstrap_draws', 'bootstrap_seed', 'question_gaps', 'files',
              'analysis_code_sha256', 'plan_code_sha256', 'selectors', 'visibility_counts', 'intervention_seeds')
    source = dict(root=str(root.resolve()), evidence_sha256=expected, summary_sha256=fingerprint,
                  method=method, **subset(report, fields))
    payload = {k: v for k, v in data.items() if k not in ('analysis', 'effects', 'summary_sha256')}
    return source, payload


def records(root, table):
    with (root/f'{table}.jsonl').open(encoding='utf8') as src:
        for line in src:
            yield json.loads(line)


def compact(value):
    if isinstance(value, (dict, list)):
        return stable(value)
    if isinstance(value, float):
        check(math.isfinite(value), 'Nonfinite result')
        return format(value, '.10g')
    return value


class Tables:
    def __init__(self, dest):
        self.dest = dest
        dest.mkdir(parents=True, exist_ok=False)
        self.parts, self.rows = Counter(), Counter()
        self.columns, self.files, self.open = {}, {}, {}

    def add(self, name, row):
        cols = self.columns.setdefault(name, tuple(row))
        check(row.keys() == set(cols), f'Schema change for {name}')
        io_buffer = io.StringIO()
        writer = csv.writer(io_buffer, lineterminator='\n')
        writer.writerow(compact(row[c]) for c in cols)
        line = io_buffer.getvalue().encode()
        if name in self.open and self.open[name].tell() + len(line) > CHUNK_BYTES:
            self.close(name)
        if name not in self.open:
            self.parts[name] += 1
            f = (self.dest/f'{name}-{self.parts[name]:02d}.csv').open('xb')
            self.open[name] = f
            f.write((','.join(cols)+'\n').encode())
        check(len(line) + self.open[name].tell() <= CHUNK_BYTES, 'Oversized row')
        self.open[name].write(line)
        self.rows[name] += 1

    def close(self, name):
        f = self.open.pop(name)
        f.close()
        p = Path(f.name)
        self.files[p.name] = dict(bytes=p.stat().st_size, sha256=sha(p))

    def finish(self):
        while self.open:
            self.close(next(iter(self.open)))


def scope_info(row):
    s = row['scope'] or {}
    if row['comparison'] in EXACT_ONLY:
        check(s.get('treated_rows') is not None, 'Variable edits require an exact length')
        if row['comparison'] in CONTEXT:
            check(s.get('dose_m') and s['doses'] and 'dose_offset' in s, 'Dose scope missing')
    return dict(k=576//row['divisor'], original_rows=s.get('original_rows'), treated_rows=s.get('treated_rows'),
                by_seed=s.get('by_seed'),
                swaps=s.get('swaps'), factor_d=s.get('factor_d'), factor_c=s.get('factor_c'),
                dose_m=s.get('dose_m'), offset=s.get('dose_offset'), doses=s.get('doses'))


def select(row, *, tight=False):
    """Keep a main table and exact-length dose cells. Never pool across doses."""
    if (row['comparison'] in EXACT_ONLY) != (row['scope'] is not None):
        return False
    role = row['contrast_role']
    if row['area'] != 'all':
        return (not tight and row.get('subset') == 'available' and row['scope'] is None
                and role in ('baseline', 'matched', 'interaction'))
    if tight or row.get('subset') != 'available':
        return role in CORE
    return True


def validate_effect(row, stat):
    """Check arm algebra and paired direction counts on unrounded values."""
    terms = row['terms']
    n = stat['n']
    check(0 <= stat['pieces'] <= n and len(terms) in (2, 4), 'Invalid sample or contrast')
    if not n:
        check(not stat.get('effects'), 'Estimate for empty population')
        return
    binary = row['kind'] == 'binary'
    rules = RULES if binary else RULES[:2]
    check([w for _, w in terms] == ([-1, 1] if len(terms) == 2 else [1, -1, -1, 1]), 'Arm order')
    check(set(stat['arms']) == {key for key, _ in terms}, 'Arm set')
    for metric in (('margin', 's') if binary else ('margin',)):
        delta = sum(sign * stat['arms'][label][metric] for label, sign in terms)
        check(abs(delta-stat['effects'][metric]['mean']) < 1e-8, 'Margin algebra')
    for rule in rules:
        for measure in (('correct', 'alarm') if binary else ('correct',)):
            delta = sum(sign * stat['arms'][label]['reads'][rule][measure] for label, sign in terms)
            check(abs(delta-stat['effects'][f'{measure}_{rule}']['mean']) < 1e-9, 'Accuracy algebra')
            if len(terms) == 2:
                if measure == 'correct':
                    tr = stat['transitions'][rule]
                    gain, loss, both, neither = ('wrong_to_right', 'right_to_wrong', 'both_right', 'both_wrong')
                else:
                    tr = stat['alarm_transitions'][rule]
                    gain, loss, both, neither = ('new_yes', 'removed_yes', 'both_yes', 'neither_yes')
                check(abs(tr[gain] - tr[loss] - delta*n) < 1e-8
                      and abs(sum(tr[k] for k in (gain, loss, both, neither)) - n) < 1e-8, 'Transition mismatch')


def effect_table(out, name, row, obj, population):
    first = obj['first']
    kept = obj.get('sensitivity_n', obj['stable_n'])
    check(first['n'] + obj['missing_initial'] + obj.get('missing_truth', 0) == obj['eligible']
          and 0 <= kept <= obj['stable_n'] <= first['n'], 'Invalid stability denominator')
    check(obj['stable'] is None and first['n'] == kept
          or obj['stable'] is not None and obj['stable']['n'] == kept, 'Missing sensitivity estimate')
    meta = subset(row, STRATA + CONTRAST) | scope_info(row)
    meta.update(subset=population, terms=row['terms'], eligible=obj['eligible'],
                missing_truth=obj.get('missing_truth'), missing_initial=obj['missing_initial'],
                first_n=first['n'], stable_n=obj['stable_n'], sensitivity_n=kept,
                missing_replay=obj.get('missing_replay_n'), unstable=obj.get('unstable_n'))
    for phase in ('first', 'stable'):
        stat = obj[phase]
        if stat is None:
            continue
        validate_effect(row, stat)
        result = meta | dict(phase=phase, n=stat['n'], pieces=stat['pieces'], draws=stat['bootstrap_draws'])
        for field in METRICS:
            metric = stat.get('effects', {}).get(field, {})
            result[field] = metric.get('mean')
            result[field+'_macro'] = metric.get('class_macro')
            result[field+'_lo'], result[field+'_hi'] = metric.get('ci95') or (None, None)
        for rule in RULES:
            tr = stat.get('transitions', {}).get(rule, {})
            for k in ('wrong_to_right', 'right_to_wrong', 'both_right', 'both_wrong', 'retention', 'recovery'):
                result[k+'_'+rule] = tr.get(k)
            alarms = stat.get('alarm_transitions', {}).get(rule, {})
            for k in ('new_yes', 'removed_yes', 'both_yes', 'neither_yes'):
                result[k+'_'+rule] = alarms.get(k)
        # Arm arrays are in the same order as the signed contrast, including the four factorial cells.
        arms = [stat['arms'][key] for key, sign in row['terms']] if stat['n'] else []
        for key in ('margin', 's', 's_minus_tau'):
            result['arms_'+key] = [float(compact(a[key])) for a in arms if key in a] or None
        for rule in RULES:
            for m in ('valid', 'correct', 'alarm'):
                result[f'arms_{rule}_{m}'] = [float(compact(a['reads'][rule][m])) for a in arms
                                             if m in a['reads'].get(rule, {})] or None
        out.add(name, result)


def process_primary(out, root):
    for record in records(root, 'coverage'):
        for key in ('design_pairs', 'eligible_pairs', 'planned_pairs'):
            record.setdefault(key, None)
        out.add('coverage', {k: v for k, v in record.items() if k != 'exact_scopes'})
    for record in records(root, 'replays'):
        out.add('replays', record)
    for table in ('baseline', 'effects'):
        for r in records(root, table):
            if select(r):
                if r['comparison'] in CONTEXT:
                    target = 'dose'
                elif r['comparison'] in EXACT_ONLY:
                    target = 'length'
                else:
                    target = table
                effect_table(out, target, r, r, r['subset'])
    for row in records(root, 'directions'):
        if row['area'] != 'all':
            continue
        lengths = row['direction_family'] == 'background-fixed-full-and-short'
        if (row['scope'] is not None) != lengths:
            continue
        for phase in ('first', 'stable'):
            stat = row[phase]
            if stat is None:
                continue
            for measure, counts in stat['expected_direction'].items():
                result = subset(row, ('selector', 'divisor', 'visibility', 'direction_family', 'kind',
                                      'eligible', 'scope', 'stable_n'))
                field = measure if measure == 'margin' else 'correct_'+measure
                arms = stat['effects']
                result.update(phase=phase, n=stat['n'], measure=field, **counts,
                              signs={k: v['expected_sign'] for k, v in arms.items()},
                              effects={k: float(compact(v['effect'][field]['mean'])) for k, v in arms.items()})
                out.add('directions', result)


def process_tight(out, root):
    for r in records(root, 'coverage'):
        if r['scope'] is None:
            out.add('balance', {k: v for k, v in r.items() if k != 'scope'})
    for row in records(root, 'effects'):
        if select(row, tight=True):
            effect_table(out, 'tight', row, row['tight'], 'tight')
    for r in records(root, 'common-effects'):
        if r['area'] != 'all':
            continue
        common = subset(r, ('divisor', 'comparison', 'visibility', 'area', 'scope', 'status',
                            'eligible_by_selector', 'tight_by_selector', 'roster_views',
                            'common_eligible', 'common_tight'))
        out.add('common-coverage', common)
        for contrast in r['contrasts']:
            if contrast['contrast_role'] not in CORE:
                continue
            check(set(contrast['by_selector']) == set(r['selectors']), 'Missing selector')
            for sel, item in contrast['by_selector'].items():
                row = common | dict(selector=sel) | subset(contrast, CONTRAST + ('terms',))
                obj = subset(contrast, ('eligible', 'missing_initial', 'missing_truth'))
                # Replay failures belong to each selector, but the sensitivity sample is shared.
                obj.update(first=item['first'], stable=item['stable'], sensitivity_n=contrast['stable_n'])
                obj.update(subset(item['replay_audit'], ('stable_n', 'unstable_n', 'missing_replay_n')))
                check(obj['first']['n'] == contrast['first_n'], 'Shared sample sizes differ')
                effect_table(out, 'tight-common', row, obj, 'tight-common')


def export(root, expected, dest, *, match=None, match_sha=None, disjoint=False):
    mode = 'disjoint' if disjoint else 'effects'
    src, signature = verify(root, expected, mode)
    sources = [src]
    check(bool(match) == bool(match_sha) and not (disjoint and match), 'Specify matched data only for primary run')
    if match:
        second, other = verify(match, match_sha, 'matchcheck')
        check(signature == other, 'Effect and match analyses must use identical receipts')
        shared = set(src) - {'schema', 'method', 'files', 'root', 'evidence_sha256', 'summary_sha256',
                             'analysis_code_sha256'}
        check(subset(src, shared) == subset(second, shared), 'Match analysis parameters differ')
        sources.append(second)
    out = Tables(dest)
    try:
        process_primary(out, root)
        if match:
            process_tight(out, match)
    finally:
        out.finish()
    check(all(out.rows[t] for t in ['baseline', 'effects', 'coverage', 'replays']), 'Incomplete effects')
    summary = dict(schema='e002-exhibit-v1', sources=sources, calibration_sha256=signature['calibration'],
                   wrapper_sha256=signature['wrapper'], runs_sha256=signature['runs_sha256'],
                   script_sha256=sha(__file__), files=out.files, rows=out.rows)
    (dest/'manifest.json').write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)+'\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--effects', required=True, type=Path)
    p.add_argument('--sha256', required=True)
    p.add_argument('--match', type=Path)
    p.add_argument('--match-sha256')
    p.add_argument('--disjoint', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    summary = export(a.effects, a.sha256, a.output, match=a.match, match_sha=a.match_sha256, disjoint=a.disjoint)
    print(sha(a.output/'manifest.json'), dict(summary['rows']))


if __name__ == '__main__':
    main()
