"""Export compact, ID-free tables from verified E001 stages. All fractions are unscaled."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics as st

from audit_results import STAGES, audit, close, lines, predictions, read, require, sha

ENDPOINTS = ('tiny_recall', 'recall', 'fpr', 'image_auroc', 'image_ap', 'pixel_ap', 'balanced_accuracy',
             'invalid_rate', 'roc_tiny_recall_at_5pct', 'roc_recall_at_5pct')


def take(obj, keys, prefix=''):
    return {prefix + k: obj.get(k) for k in keys}


def csv_file(file, data):
    keys = list(dict.fromkeys(k for row in data for k in row))
    with file.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        for row in data:
            writer.writerow({k: format(v, '.12g') if isinstance(v, float) else v for k, v in row.items()})


def write_json(file, doc):
    with file.open('x', encoding='utf-8') as f:
        json.dump(doc, f, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def joined(arms):
    return '|'.join(map(str, sorted(arms)))


def effect(metric):
    lo, hi = metric['ci'] or (None, None)
    return dict(base=metric['base'], candidate=metric['candidate'], delta=metric['delta'], lo=lo, hi=hi,
                draws=metric['valid_resamples'], degenerate=metric['degenerate'])


def export_class(tables, tag, rec):
    for key, metric in rec['metrics'].items():
        a, ref, support, layer = key.split('.')
        meta = dict(**tag, arm=a, ref=ref, support=support, layer=layer, status=metric['status'])
        if metric['status'] != 'passed':
            tables['scores'].append(meta)
            continue
        peak = metric.get('peak', {})
        cal = metric['calibration']
        tables['scores'].append({
            **meta, **take(cal, ('n', 'rank', 'ties', 'false_positives'), 'cal_'), 'threshold': cal['threshold'],
            **take(metric['groups'], ('normal_groups', 'positive_groups', 'tiny_groups')),
            **metric['counts'], **take(metric, ENDPOINTS),
            **take(peak, ('tiny_recall', 'recall', 'fpr', 'image_auroc', 'image_ap'), 'peak_'),
            **take(metric.get('pixel', {}), ('pixels', 'positives', 'histogram_ap', 'bootstrap_method',
                                              'scratch_peak_bytes'), 'px_'), 'sort_s': metric.get('pixel_seconds'),
        })
        if layer not in ('16', 'lang') or ref != 'M' or support != 'ref' or tag['dataset'] != 'a2':
            continue
        lights = dict(metric['by_lighting'])
        if 'nonstandard' in metric['by_lighting_group']:
            lights['other_pooled'] = metric['by_lighting_group']['nonstandard']
        for lighting, value in lights.items():
            tables['lighting'].append(dict(**tag, arm=a, layer=layer, lighting=lighting,
                                            **value['counts'], **take(value, ENDPOINTS[:5]+ENDPOINTS[6:8])))
    for key, pair in rec['comparisons'].items():
        ident = dict(**tag, pair=key)
        for name, metric in pair['metrics'].items():
            if metric['delta'] is None:
                continue
            tables['paired'].append(dict(**ident, metric=name, common=len(pair['common_ids']),
                                         base_only=len(pair['base_only_ids']),
                                         candidate_only=len(pair['candidate_only_ids']), **effect(metric)))
        if key.split('/')[0] not in ('16', 'lang', 'reference', 'support'):
            continue
        for kind, change in pair['changes'].items():
            for subset in ('all', 'tiny', 'normal', 'positive'):
                if change[subset]:
                    tables['changes'].append(dict(**ident, kind=kind, subset=subset, **change[subset]))


def export_regions(tables, tag, folder, spec, rows, scores, report):
    components = list(lines(folder/'components.jsonl'))
    by_image = Counter()
    for c in components:
        by_image[c['id']] += c['area']
    require(by_image == {i: rows[i]['mask_pixels'] for i in spec['queries'] if rows[i]['label']},
            'component areas', tag)
    for tiny, scope in [(True, 'tiny'), (False, 'other_positive')]:
        selected = [c for c in components if c['tiny'] == tiny]
        if not selected:
            continue
        for arm in selected[0]['arms']:
            key = arm+'.M.ref.16'
            metric = report['metrics'][key]
            cutoff = metric.get('calibration', {}).get('threshold')
            samples = defaultdict(list)
            for c in selected:
                samples[c['id']].append(c['arms'][arm]['vanished'])
            contrasts = [c['source_contrast'] for c in selected if c['source_contrast'] is not None]
            deltas = [c['arms'][arm]['delta'] for c in selected if c['arms'][arm]['delta'] is not None]
            lost = {i for i, flags in samples.items() if all(flags)}
            scored = set(samples) & scores[key].keys() if cutoff is not None else set()
            missed = {i for i in scored if scores[key][i] <= cutoff}
            if arm == 'N':
                require(not lost and not any(deltas), 'native identity', tag)
            tables['components'].append(dict(
                **tag, subset=scope, arm=arm, images=len(samples), regions=len(selected),
                area_median=st.median(c['area'] for c in selected),
                short_side_median=st.median(c['short_side'] for c in selected),
                touching_edge=sum(c['touches_edge'] for c in selected),
                vanished=sum(c['arms'][arm]['vanished'] for c in selected),
                some_vanished_images=sum(any(flags) for flags in samples.values()),
                all_vanished_images=len(lost), contrast_valid=len(deltas),
                mean_source_contrast=st.mean(contrasts) if contrasts else None,
                mean_contrast_change=st.mean(deltas) if deltas else None,
                median_contrast_change=st.median(deltas) if deltas else None,
                contrast_decreased=sum(d < 0 for d in deltas),
                scored_images=len(scored), missed=len(missed), missed_all_vanished=len(missed & lost),
                missed_any_remaining=len(missed - lost),
            ))


def export_macro(tables, stage, summary):
    for key, combo in summary['aggregate'].items():
        scopes = {**combo['by_dataset'], 'equal_dataset': combo['equal_dataset'], 'equal_class': combo['equal_class']}
        for scope, data in scopes.items():
            for name, m in data.items():
                if m['delta'] is None:
                    continue
                tables['macro'].append(dict(stage=stage, pair=key, scope=scope, metric=name,
                                            participants=joined(m['participants']), **effect(m)))


def export_clock(tables, tag, jobs, spec, report):
    for mode in ('vision', 'first', 'generate'):
        if 'timing-'+mode not in jobs:
            continue
        cat = spec['category']
        path, = jobs['timing-'+mode].glob('*/'+cat)
        prof, = jobs['profile-'+mode].glob('*/'+cat)
        info = read(path/'timing.json')
        samples = list(lines(path/'times.jsonl'))
        for arm in info['arms']:
            recs = [x for x in samples if x['arm'] == arm]
            stats = report['timing'][mode+'/'+cat][arm]
            require(len(recs) == stats['n'] == len(spec['timed'])*4
                    and close(st.median(x['seconds'] for x in recs), stats['p50']),
                    'clock coverage', mode, tag, arm)
            timing = info['stats'][arm]
            profile_file = prof/f'profile-{arm}.json'
            trace = read(profile_file) if profile_file.exists() else {}
            dispatch = {e['name']: e['calls'] for e in trace.get('kernels', [])
                        if e['name'].startswith('aten::_scaled_dot_product_')}
            require(dispatch or not trace, 'no actual dispatch', tag, mode, arm)
            meta = dict(**tag, mode=mode, arm=arm, uuid=info['uuid'])
            extra = timing.get('p50_plus_build_per_query_s', {})
            tables['resources'].append(dict(
                **meta, unique_inputs=len(spec['timed']), warmup=info['warmup'],
                read_decode_verify_median_s=st.median(info['read_decode_verify_s'][i] for i in spec['timed']),
                cold_after_import_s=info['cold_after_import_s'], build_s=info['reference_build_s'],
                **{'p50_build_div_'+n+'_s': v for n, v in extra.items()},
                query_rows=recs[0]['rows'], reference_rows=recs[0].get('reference_rows'),
                prompt_tokens=recs[0].get('prompt_tokens'),
                **{k+'_range': joined(set(x[k] for x in recs)) for k in ['generated_tokens'] if k in recs[0]},
                dispatch=joined(k.split('product_')[-1]+'='+str(v) for k,v in dispatch.items()),
                **{k+'_s': v for k, v in trace.get('segments_s', {}).items()},
            ))


def round_checks(samples):
    """Preserve the official series. Report sensitivity to each complete repetition."""
    by_rep = defaultdict(list)
    for r in samples:
        by_rep[r['repetition']].append(r['seconds'])
    require(set(by_rep) == set(range(4)) and len({len(v) for v in by_rep.values()}) == 1,
            'unbalanced clock repetitions')
    result = dict(n=len(samples), p50=st.median(r['seconds'] for r in samples))
    for i in range(4):
        result[f'rep_{i}_p50'] = st.median(by_rep[i])
        result[f'omit_{i}_p50'] = st.median(x for j in range(4) if j != i for x in by_rep[j])
    return result


def clock_sensitivity(tables, stage, jobs, summary):
    for mode in ('vision', 'first', 'generate'):
        root = jobs.get('timing-'+mode)
        if root is None:
            continue
        series = defaultdict(list)
        for path in sorted(root.glob('*/*/times.jsonl')):
            cat = path.parent.name
            active = read(path.parent/'timing.json')['arms']
            for r in lines(path):
                if r['arm'] in active:
                    for scope in (cat, 'pooled'):
                        series[scope, r['arm']].append(r)
        for (scope, arm), samples in sorted(series.items()):
            key = mode if scope == 'pooled' else mode+'/'+scope
            official = summary['timing'][key][arm]
            if official['n'] != len(samples):
                # Unpaired optional measurements are retained only in raw logs.
                require(arm in ('Half','N'), 'primary clock coverage', stage, mode, scope, arm)
                continue
            result = round_checks(samples)
            require(close(result['p50'], official['p50']), 'clock median', stage, mode, scope, arm)
            tables['rounds'].append(dict(stage=stage, mode=mode, scope=scope, arm=arm, **result))


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec='milliseconds')


def export_attempts(tables, root, stage, jobs):
    for attempt in sorted(root.glob('*/*')):
        records = [read(f) for f in sorted(attempt.glob('*/exit.json'))]
        if not records:
            continue
        start = min(x['start_unix'] for x in records)
        end = max(x['start_unix'] + x['elapsed_s'] for x in records)
        counts = Counter(f.name for f in attempt.glob('*/*/*.jsonl'))
        tests = [read(f) for f in attempt.glob('*/attention.json')]
        # Timing resets the CUDA counter per item. A final done.json alone can miss H or N.
        peaks = [read(f) for f in attempt.glob('*/*/done.json')]
        for f in attempt.glob('*/*/times.jsonl'):
            peaks.extend(take(r, ('allocated', 'reserved')) for r in lines(f))
        for f in attempt.glob('*/*/oom.jsonl'):
            peaks.extend(r for r in lines(f) if 'allocated' in r)
        tables['attempts'].append(dict(
            stage=stage, task=attempt.parent.name, attempt=attempt.name, used=attempt in jobs.values(),
            started=utc(start), ended=utc(end), elapsed_s=end-start, workers=len(records),
            failures=sum(x['code'] != 0 for x in records), gpu_hours=sum(x['gpu_hours'] for x in records),
            devices=joined(p.parent.name for p in attempt.glob('*/exit.json')),
            oom_logs=counts['oom.jsonl'],
            math_max_abs=max((x['math_max_abs'] for x in tests), default=None),
            dispatched_max_abs=max((x['dispatched_max_abs'] for x in tests), default=None),
            peak_allocated=max((r['allocated'] for r in peaks), default=None),
            peak_reserved=max((r['reserved'] for r in peaks), default=None),
        ))


def export(base, out, through='P3'):
    rows, config, stages, decisions = audit(base, through)
    tables = defaultdict(list)
    index = dict(run_id=base.name, stages={}, decisions=decisions)
    for stage, data in stages.items():
        folder, jobs, specs, summary = (data[k] for k in ('scores', 'jobs', 'specs', 'report'))
        export_attempts(tables, base/stage, stage, jobs)
        index['stages'][stage] = dict(score_dir=folder.name, stage_sha256=sha(base/stage/'accepted.json'),
            gpu_hours=data['receipt']['gpu_hours'], verified_readouts=data['checks'],
            cpu_schedule=data['schedule'],
            queries=sum(len(v['queries']) for v in specs.values()),
            calibration=sum(len(v['cal']) for v in specs.values()),
            missing={k: len(v) for k, v in summary['missing'].items()})
        if stage == 'P1':
            index['p1_checks'] = summary['p1']
            continue
        if stage in ('P2b', 'P3'):
            export_macro(tables, stage, summary)
        clock_sensitivity(tables, stage, jobs, summary)
        for scope, timing in summary['timing'].items():
            mode, _, name = scope.partition('/')
            for arm, rec in timing.items():
                tables['timing'].append(dict(stage=stage, mode=mode, scope=name or 'pooled', arm=arm, **rec))
        for cat, spec in specs.items():
            tag = dict(stage=stage, dataset=spec['dataset'], category=cat)
            rec = read(folder/cat/'class.json')
            export_class(tables, tag, rec)
            scores, answers = predictions(jobs, spec)
            export_regions(tables, tag, folder/cat, spec, rows, scores, rec)
            export_clock(tables, tag, jobs, spec, summary)
            example = rows[spec['queries'][0]]
            shapes = config['shapes'][str(example['width'])+'x'+str(example['height'])]
            for arm in dict.fromkeys(c['arm'] for c in spec['cases']):
                meta = shapes[arm]
                tables['shapes'].append(dict(**tag, **{k:v for k,v in meta.items() if k not in ('grid_thw','14','28')},
                    **{f'{k}_{stride}':meta[stride][k] for stride in ('14','28') for k in ('mixed','padding','valid')}))
            for key, reply in answers.items():
                labels = [reply[i] for i in spec['queries']]
                tables['answers'].append(dict(**tag, arm=key.split('.')[0], n=len(labels), yes=labels.count(1),
                    no=labels.count(0), invalid=labels.count(None), **{
                    name+'_yes': sum(reply[i] == 1 for i in spec['queries'] if condition(rows[i]))
                    for name, condition in [('tiny', lambda r:r['tiny']), ('positive', lambda r:r['label']),
                                            ('normal', lambda r:not r['label'])]}))
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        csv_file(out/(name+'.csv'), table)
        print(name, len(table))
    write_json(out/'evidence.json', index)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('campaign', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--through', choices=STAGES, default='P3')
    args = cli.parse_args()
    export(args.campaign.resolve(), args.destination, args.through)
