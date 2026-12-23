"""Apply the registered E002 criteria to design and sealed-review aggregate tables."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnostics.effects import DIRECTION_FAMILIES
from diagnostics.exhibit import verify as verify_receipts
from diagnostics.primary_summary import joint_status, interval_status
from panel_release import (PINNED, ROSTER, SHARED, Tables, check, check_files, pinned, put, rows,
                           sha, subset)


BASE = Path(__file__).resolve().parent
CRITERIA = 'd09197bdcad5f8e92cad21d4333b98abd515a636f4910884da25897d2e5d40b1'
PROVENANCE = '314b6185ef81dad0ddcf7d59a2440f935d855ac6186fb721a583f52703b3ccd3'
BUDGETS = [(h, k) for h in ROSTER for k in ('192', '72')]
QUESTIONS = ('type', 'location')
PANEL = [('defect-remove', 'target-vs-ordinary'), ('defect-add', 'target-vs-ordinary'),
         *(('factorial-near'+r, c) for r in '12' for c in ('both-vs-d', 'interaction'))]


def integer(value):
    return int(value) if value not in (None, '') else 0


def ratio_count(value, total):
    if total == 0:
        return 0
    n = float(value) * total
    check(0 <= n <= total and abs(round(n)-n) < 1e-5, 'Conditional rate does not recover a valid count')
    return round(n)


def normalize(row, review):
    names = ('control_follows_original', 'control_follows_original_given_correct', 'control_invalid') if review else (
        'original_truth_correct', 'original_given_baseline_correct', 'invalid')
    n = integer(row['n'])
    check(n == integer(row['expected']), 'Missing Full controls')
    correct = integer(row.get('before'))
    original_given = ratio_count(row.get(names[1]), correct)
    keys = ('n', 'expected', 'before', 'after', 'wrong_to_right', 'right_to_wrong', 'both_right', 'both_wrong')
    data = {k:integer(row.get(k)) for k in keys}
    check(data['after'] + data['right_to_wrong'] == correct + data['wrong_to_right']
          and data['both_right'] + data['right_to_wrong'] == correct
          and data['both_wrong'] + data['wrong_to_right'] == n-correct, 'Broken Full transitions')
    data.update(subset(row, ('kind', 'variant', 'rule', 'slice')))
    for k in ('delta_pp', 'lo_pp', 'hi_pp'):
        data[k] = float(row[k]) if row.get(k) not in ('', None) else None
    data.update(original_target=integer(row[names[0]]), original_target_given_correct=original_given,
                invalid=integer(row[names[2]]), original_invalid=row.get('original_invalid'))
    return data


def load_design_controls():
    root = BASE.parent/'E001-lightweight-routing/results/real-quality'
    proof = pinned(root/'provenance.json', PROVENANCE)
    spec, = proof['tables']['controls']
    path = root/spec['file']
    check(sha(path) == spec['sha256'] and path.stat().st_size == spec['bytes'], 'Unverified controls')
    with path.open(newline='', encoding='utf-8') as f:
        items = list(csv.DictReader(f))
    check(len(items) == spec['rows'], 'Incomplete design Full controls')
    return proof, [normalize(r, False) for r in items if
                   (r['cohort'], r['edge'], r['arm'], r['projection']) == ('design', '672', 'full', 'last')]


def control_check(records, kind):
    selected = {}
    for r in records:
        if r['kind'] != kind or r['rule'] != 'generated':
            continue
        key = r['variant'], r['slice']
        check(key not in selected, 'Duplicate control cell')
        selected[key] = r
    text = selected.get(('text-only', 'visible'), {})
    both, normal, visible = [selected.get(('swapped-image', role), {}) for role in ('all', 'normal', 'visible')]
    reorder = selected.get(('reordered-options', 'visible'), {})
    fields = [text.get('n'), normal.get('n'), visible.get('n'), reorder.get('before')]
    complete = all(fields)
    if both and visible and normal:
        for name in ('n', 'after', 'original_target', 'invalid'):
            check(both[name] == normal[name] + visible[name], 'Swap sides do not sum to the same roster')
        check(both['after'] + both['original_target'] <= both['n'], 'Uninformative swap included')
    complete = complete and bool(both)
    ci = [text.get('lo_pp'), text.get('hi_pp')]
    strict = interval_status([x/100 for x in ci] if None not in ci else None, -1)
    follows = both['after'] > both['original_target'] and normal['after'] > 0 if complete else None
    moves = reorder['both_right'] > reorder['original_target_given_correct'] if complete else None
    if complete:
        check(reorder['before'] >= reorder['both_right'] + reorder['original_target_given_correct'],
              'Reordered correct letters must differ')
    status = 'missing' if not complete else ('signals' if strict == 'supports' and follows and moves else 'insufficient')
    return dict(kind=kind, text_n=text.get('n'), full=text.get('before'), text=text.get('after'),
                text_lo_pp=ci[0], text_hi_pp=ci[1], text_direction=strict, swap_n=both.get('n'),
                swap_target=both.get('after'), swap_prior=both.get('original_target'),
                to_visible_n=normal.get('n'), to_visible=normal.get('after'),
                to_normal_n=visible.get('n'), to_normal=visible.get('after'),
                remapped_n=reorder.get('before'), remapped_target=reorder.get('both_right'),
                remapped_prior=reorder.get('original_target_given_correct'), result=status)


def index(records, *fields):
    lookup = {}
    for r in records:
        key = tuple(r[field] for field in fields)
        check(key not in lookup, f'Duplicate key {key}')
        lookup[key] = r
    return lookup


def repeat(a, b):
    if a == b and a in ('supports', 'opposes'):
        return a
    return 'missing' if None in (a, b) or '' in (a, b) else 'not-established'


def changes_direction(reference, value):
    if reference in (None, '') or value in (None, ''):
        return None
    a, b = float(reference), float(value)
    return abs(a) > 1e-10 and abs(b) > 1e-10 and (a*b < 0)


def background(groups):
    collection = {}
    for row in groups:
        if row['phase'] != 'first' or not row['scope']:
            continue
        key = tuple(row[k] for k in ('selector', 'k', 'kind', 'family', 'scope'))
        item = collection.setdefault(key, {})
        check(row['operation'] not in item, 'Repeated operation in one background group')
        item[row['operation']] = row
    result = {}
    for key, members in collection.items():
        signs = dict(DIRECTION_FAMILIES[key[3]])
        check({op:int(r['sign']) for op, r in members.items()} == signs, 'Incomplete background comparison')
        status = joint_status([row['direction'] for row in members.values()])
        first = next(iter(members.values()))
        check(all(r['n'] == first['n'] and r['family_result'] == status for r in members.values()),
              'Non-paired background members')
        result[key] = dict(n=first['n'], all_support=first['all_support'], any_oppose=first['any_oppose'],
                           status=status if int(first['n']) else None)
    return result


def verified(ref, primary=False):
    root = Path(ref[0])
    summary = pinned(root/'summary.json', ref[1])
    if primary:
        check(summary['schema'] == 'e002-primary-audit-v1' and summary['script_sha256'] ==
              sha(BASE/'diagnostics/primary_summary.py'), 'Unverified primary audit')
        files = summary['tables']
    else:
        check(summary['schema'] == 'e002-panel-tables-v1' and subset(summary, PINNED) == PINNED
              and summary['script_sha256'] == sha(BASE/'panel_release.py'), 'Unverified panel export')
        files = summary['files']
    check(summary['scope'] == 'all', 'Cannot use a pilot for cross-panel decisions')
    check_files(root, files)
    return summary, lambda t: rows(root, {'files':files, 'rows':summary['rows']}, t)


def view_effects(reader):
    return index((r for r in reader('effects-qa') if r['visibility'] == 'visible' and
                  (r['comparison'], r['contrast']) in PANEL), 'selector', 'k', 'kind', 'comparison', 'contrast')


def batch(summary, reader, audit, measures, controls):
    check(not summary['disjoint'] and summary['pairs'] == summary['frozen_pairs'] and
          all(summary[k] == audit[k] for k in ('split', 'pairs', 'cohort_sha256', 'frozen_pairs'))
          and audit['sources'] == summary['interventions'], 'Different primary and panel analyses')
    deletion = index(measures('primary'), 'selector', 'k')
    qa = view_effects(reader)
    for key in BUDGETS:
        r = deletion[key]
        effect = qa.get((*key, 'location', 'defect-remove', 'target-vs-ordinary'))
        if effect:
            check(all(r[a] == effect[b] for a, b in (('comparable', 'n'), ('delta', 'correct_strict'),
                       ('lo', 'correct_strict_lo'), ('hi', 'correct_strict_hi'), ('direction', 'direction'))),
                  'Different location deletions')
        else:
            check(int(r['comparable']) == 0, 'Missing comparable location effects')
    return dict(primary=deletion, qa=qa, controls=controls, background=background(measures('background-groups')),
                alarm=index(reader('baseline-alarm'), 'selector', 'k', 'visibility'))


def decisions(out, design, review, clean):
    directions = []
    for key in BUDGETS:
        a, b = design['primary'][key], review['primary'][key]
        drop = clean.get((*key, 'location', 'defect-remove', 'target-vs-ordinary'), {})
        output = dict(selector=key[0], k=key[1], role='control' if key[0] == 'uniform' else 'primary')
        for label, r in (('design', a), ('review', b)):
            for k in ('visible', 'edit_eligible', 'no_target_question', 'comparable', 'delta', 'lo', 'hi', 'direction',
                      'stable', 'stable_delta', 'tight_n', 'tight_delta'):
                output[label+'_'+k] = r[k]
            for check_type in ('stable', 'tight'):
                output[label+'_'+check_type+'_flipped'] = changes_direction(r['delta'], r[check_type+'_delta'])
        output.update(clean_n=drop.get('n'), clean_delta=drop.get('correct_strict'),
                      clean_flipped=changes_direction(a['delta'], drop.get('correct_strict')),
                      repetition=repeat(a['direction'], b['direction']))
        if output['role'] == 'primary':
            directions.extend((a['direction'], b['direction']))
        out.add('deletion', output)
        for label, record in (('design', design), ('review', review)):
            for side in ('visible', 'normal'):
                r = record['alarm'][(*key, side)]
                out.add('alarms', dict(batch=label, **subset(r, ('selector', 'k', 'visibility', 'n',
                        'arms_strict_correct', 'arms_strict_valid', 'arms_tolerant_correct', 'arms_tau_alarm',
                        'new_yes_tau', 'removed_yes_tau', 'alarm_tau', 'alarm_tau_lo', 'alarm_tau_hi', 'alarm_check'))))
        for task, (op, contrast) in itertools.product(QUESTIONS, PANEL):
            if (op, task) == ('defect-remove', 'location'):
                continue
            tag = (*key, task, op, contrast)
            a, b = design['qa'].get(tag, {}), review['qa'].get(tag, {})
            row = dict(selector=key[0], k=key[1], task=task, comparison=op, contrast=contrast,
                       repetition=repeat(a.get('direction'), b.get('direction')))
            for label, r in (('design', a), ('review', b)):
                for field in ('n', 'correct_strict', 'correct_strict_lo', 'correct_strict_hi', 'direction',
                              'arms_strict_correct', 'margin', 'margin_lo', 'margin_hi'):
                    row[label+'_'+field] = r.get(field)
            out.add('secondary', row)
    l, r = design['background'], review['background']
    for key in sorted(l.keys() | r.keys()):
        a, b = l.get(key, {}), r.get(key, {})
        result = dict(zip(('selector', 'k', 'task', 'family', 'scope'), key))
        for label, record in (('design', a), ('review', b)):
            for field in ('n', 'all_support', 'any_oppose', 'status'):
                result[label+'_'+field] = record.get(field)
        result['repetition'] = repeat(a.get('status'), b.get('status'))
        out.add('background', result)
    for label, arm in (('design', design), ('review', review)):
        for task in QUESTIONS:
            out.add('controls', dict(batch=label, **control_check(arm['controls'], task)))
        for record in arm['controls']:
            out.add('control-detail', dict(batch=label, **record))
    check(len(directions) == 8, 'Missing primary samples')
    return joint_status(directions)


def verify_programs(code):
    for name in ('decision_tables.py', 'panel_release.py', 'dose_summary.py', 'panel_figures.py'):
        check(code.get('E002/' + name) == sha(BASE/name), 'Changed prelocked E002 program ' + name)


def omitted_pair(design, clean, measures, source, signature, code):
    check(design['split'] == clean['split'] == 'design' and clean['disjoint']
          and design['pairs'] == clean['frozen_pairs'] == design['frozen_pairs'] == clean['pairs']+1
          and design['pieces'] == design['views'] == 2*design['pairs']
          and clean['pieces'] == clean['views'] == 2*clean['pairs']
          and 2 <= design['questions'] - clean['questions'] <= 6
          and all(design[k] == clean[k] for k in ('cohort_sha256', 'calibration_sha256', 'runs_sha256')),
          'Different design or incorrect one-pair omission')
    check(source['method'] == 'disjoint' and clean['interventions'] == [source['evidence_sha256']]
          and subset(source, SHARED) == subset(clean, SHARED)
          and source['analysis_code_sha256'] == subset(code, ('effects.py', 'effects_reads.py', 'effects_stats.py'))
          and signature['wrapper'] == code['receipts.py']
          and signature['calibration'] == clean['calibration_sha256']
          and signature['runs_sha256'] == clean['runs_sha256']
          and signature['images'] == design['views'] and signature['scope'] == 'all',
          'Different disjoint receipts')
    check(all(0 <= int(r['n']) <= int(r['eligible']) <= clean['pairs'] for r in measures.values()),
          'Disjoint count exceeds roster')
    return measures


def main(args):
    prereg = pinned(Path(args.prelock[0]), args.prelock[1])
    verify_programs(prereg['protocol']['code_sha256'])
    spec = prereg['spec']
    refs = spec['artifacts']
    hypotheses = pinned(BASE/'review_hypotheses.json', CRITERIA)
    check(refs['criteria']['sha256'] == CRITERIA and hypotheses == spec['hypotheses'], 'Wrong hypotheses')
    a, ar = verified(args.design)
    b, br = verified(args.review)
    c, cr = verified(args.clean)
    ax, am = verified(args.design_primary, True)
    bx, bm = verified(args.review_primary, True)
    check(a['split'] == 'design' and b['split'] == 'sealed-review' and a['cohort_sha256'] != b['cohort_sha256']
          and a['runs_sha256'] != b['runs_sha256'] and b['prelock_sha256'] == args.prelock[1]
          and a['calibration_sha256'] == b['calibration_sha256'] == refs['calibration']['sha256']
          and a['interventions'] == [refs[k]['sha256'] for k in ('selection', 'matchcheck')]
          and refs['primary_summary']['sha256'] == args.design_primary[1],
          'Comparison does not follow prelock')
    source, signature = verify_receipts(Path(args.clean_receipts[0]), args.clean_receipts[1], 'disjoint')
    clean = omitted_pair(a, c, view_effects(cr), source, signature, prereg['protocol']['code_sha256'])
    design_lock, controls = load_design_controls()
    check(all(design_lock[k] == a[k] for k in ('cohort_sha256', 'calibration_sha256')), 'Design controls changed')
    ctr = pinned(Path(args.controls[0]), args.controls[1])
    check(ctr['schema'] == 'e002-review-full-control-scores-v1'
          and all(ctr[k] == b[k] for k in ('cohort_sha256', 'prelock_sha256', 'calibration_sha256', 'threshold', 'band'))
          and ctr['original_runs_sha256'] == b['runs_sha256'] and ctr['scorer_sha256'] ==
          sha(BASE/'diagnostics/controlscore.py'), 'Review controls changed')
    design = batch(a, ar, ax, am, controls)
    review = batch(b, br, bx, bm, [normalize(r, True) for r in ctr['controls']])
    check(not args.output.exists(), 'Require a new destination')
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)/'output'
        out = Tables(root)
        try:
            verdict = decisions(out, design, review, clean)
        finally:
            out.finish()
        report = dict(schema='e002-two-panels-v1', provenance='local-measurement', primary_result=verdict,
                      formal_acceptance='undetermined', inputs={k:v[1] for k, v in vars(args).items() if k!='output'},
                      criteria_sha256=CRITERIA, design_controls_sha256=PROVENANCE,
                      script_sha256=sha(Path(__file__)), files=out.files, rows=out.rows)
        put(root/'summary.json', report)
        root.rename(args.output)
    print(sha(args.output/'summary.json'), verdict, out.rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('prelock', 'design', 'review', 'clean', 'clean-receipts',
                 'design-primary', 'review-primary', 'controls'):
        cli.add_argument('--'+name, nargs=2, metavar=('PATH', 'SHA256'), required=True)
    cli.add_argument('--output', type=Path, required=True)
    main(cli.parse_args())
