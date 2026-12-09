"""Verify gpu41 follow-up outputs and append compact evidence to the existing JSON."""
import argparse
from ast import literal_eval
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

from occupancy import load_observations, overlapping_applications


def read(path):
    return json.loads(path.read_text())


def evidence(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=path.stat().st_size)


def stats(values):
    return dict(mean=statistics.fmean(values), median=statistics.median(values),
                p90=sorted(values)[math.ceil(.9 * len(values)) - 1])


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def original_multi(root, method, budget):
    pointer = read(root / method / str(budget) / 'multi-1/done.json')
    path = Path(pointer['evidence'])
    assert evidence(path)['sha256'] == pointer['sha256']
    data = read(path)
    assert len(data['rows']) == 100 and len(data['warmup']) == 10
    return data, evidence(path)


def source_audit(root):
    textvqa = {}
    pope = {}
    group = {}
    for method, budgets in [('bifocal', (576, 128, 192, 64)), ('s2prune', (576, 64, 192, 128, 32))]:
        manifest_path = root / f'{method}-samples/manifest.json'
        rows = read(manifest_path)['rows']
        group[method] = dict(warmup_questions=10, measured_questions=100,
                             warmup_images=len({r['image_file'] for r in rows[:10]}),
                             measured_images=len({r['image_file'] for r in rows[10:]}),
                             total_images=len({r['image_file'] for r in rows}), manifest=evidence(manifest_path))
        for budget in budgets:
            original, proof = original_multi(root, method, budget)
            assert [r['sample_id'] for r in original['rows']] == [r['id'] for r in rows[10:]]
            arm = dict(blank_output_count=sum(not r['answer'].strip() for r in original['rows']),
                       evidence=proof)
            if method == 'bifocal':
                marker = read(root / method / str(budget) / 'probe-64/done.json')
                path = Path(marker['evidence'])
                arm['attention_dispatch_operators'] = read(path)['attention_operators']
                arm['probe_evidence'] = evidence(path)
                buckets = {}
                for row in original['rows']:
                    rec = row['measured']
                    buckets.setdefault(576 + rec['text_tokens'], []).append(rec['prefill_ms'])
                if budget == 576:
                    arm['observed_prompt_length_groups'] = {
                        length: dict(n=len(times), **stats(times)) for length, times in sorted(buckets.items())
                    }
                textvqa[str(budget)] = arm
            else:
                pope[str(budget)] = arm
                if budget not in (576, 64):
                    continue
                source = root / 'pope-quality-diagnostic' / str(budget) / 'output/per_sample.csv'
                native = csv_rows(source)
                pairs = list(zip(native[10:110], original['rows'], strict=True))
                assert all(a['sample_id'] == b['sample_id'] and a['raw_answer'].strip() == b['answer']
                           and int(a['generated_tokens']) == 1 for a, b in pairs)
                arm['release_entry_crosscheck'] = {
                    'n': len(pairs),
                    'release_prefill_ms': stats([float(a['prefill_ms']) for a, _ in pairs]),
                    'formal_prefill_ms': stats([b['measured']['prefill_ms'] for _, b in pairs]),
                    'release_gpu_index': {576: 6, 64: 7}[budget], 'formal_gpu_index': 5,
                    'release_csv': evidence(source),
                }
    return dict(sample_counts=group, bifocal=textvqa, s2prune=pope)


def quality(root):
    annot_path = root / 'original/data/POPE-native/coco/coco_pope_adversarial.json'
    annotations = [json.loads(line) for line in annot_path.read_text().splitlines()]
    assert len(annotations) == 3000
    assert len({r['image'] for r in annotations}) == 500
    assert Counter(a['label'] for a in annotations) == {'yes': 1500, 'no': 1500}
    arms = {}
    scores = []
    for budget in (576, 64):
        location = root / 'quality' / str(budget)
        path = location / 'per_sample.csv'
        rows = csv_rows(path)
        upstream = read(location / 'summary.json')
        resumed = read(location / 'resume-source.json')
        src = Path(resumed['path'])
        assert evidence(src)['sha256'] == resumed['sha256']
        with src.open('rb') as prior, path.open('rb') as final:
            prefix = prior.read()
            assert final.read(len(prefix)) == prefix
        assert len(rows) == len(annotations) == upstream['num_samples']
        assert len({r['sample_id'] for r in rows}) == len(rows)
        for row, annotation in zip(rows, annotations, strict=True):
            assert row['sample_id'] == str(annotation['question_id'])
            assert row['question'] == annotation['text'] and row['gold'] == annotation['label']
            assert Path(row['image_path']).name == annotation['image']
            assert row['final_answer'] in ('yes', 'no', '')
            assert int(row['visual_tokens_before']) == 576 and int(row['visual_tokens_after']) == budget
            assert int(row['full_sequence_length']) - int(row['pruned_sequence_length']) == 576 - budget
            assert len(set(json.loads(row['selected_indices']))) == budget
            assert float(row['score']) == (row['final_answer'] == row['gold'])
        counts = Counter((r['gold'], r['final_answer']) for r in rows)
        tp, fp = counts['yes', 'yes'], counts['no', 'yes']
        tn, fn = counts['no', 'no'], counts['yes', 'no']
        no_parse = {label: counts[label, ''] for label in ('yes', 'no')}
        # The release scorer counts explicit "no" only when it computes FN.
        f1 = 2 * tp / (2 * tp + fp + fn)
        strict_f1 = 2 * tp / (2 * tp + fp + fn + no_parse['yes'])
        accuracy = (tp + tn) / len(rows)
        assert abs(f1 - upstream['f1']) < 1e-12
        assert abs(100 * accuracy - upstream['accuracy_percent']) < 1e-10
        scores.append([int(float(r['score'])) for r in rows])
        arms[str(budget)] = dict(accuracy=accuracy, release_f1=f1, all_unparsed_yes_as_fn_f1=strict_f1,
                                  counts=dict(tp=tp, fp=fp, tn=tn, fn=fn, unparsed=no_parse),
                                  generation_lengths=dict(Counter(int(r['generated_tokens']) for r in rows)),
                                  resumed_questions=resumed['n'], new_questions=len(rows) - resumed['n'],
                                  csv=evidence(path), release_summary=evidence(location / 'summary.json'),
                                  run_config=evidence(location / 'run_config.json'), prior_prefix=resumed)
    transitions = Counter(f'{left}->{right}' for left, right in zip(*scores, strict=True))
    return dict(images=500, questions=3000, annotation=evidence(annot_path), budgets=arms,
                correctness_transitions=dict(transitions),
                paper=dict(f1={'576': .839, '64': .748}, accuracy_efficiency={'576': .713, '64': .623}))


def accepted_case(marker, card, observations):
    pointer = read(marker)
    raw = Path(pointer['evidence'])
    proof = evidence(raw)
    assert proof['sha256'] == pointer['sha256']
    case = read(raw)
    assert case['gpu_index'] == card and not overlapping_applications(case, observations)
    times, _ = observations[case['gpu_uuid']]
    before, after = case['start_unix_ns'] / 1e9, case['end_unix_ns'] / 1e9
    coverage = [t for t in times if before <= t <= after]
    assert len(coverage) > 2
    gap = max(b - a for a, b in zip(coverage, coverage[1:]))
    assert max(gap, coverage[0] - before, after - coverage[-1]) < 2.0
    audit = dict(evidence=proof, telemetry=dict(samples=len(coverage), max_gap_s=gap,
                                               sampled_foreign_processes=0),
                 attempt_files={p.name: evidence(p) for p in raw.parent.iterdir() if p != raw})
    return case, audit


def attention_scopes(trace):
    events = read(trace)['traceEvents']
    ops = [event for event in events if event.get('cat') == 'cpu_op' and event.get('ph') == 'X'
           and ('attention' in event['name'] or event['name'] in ('aten::bmm', 'aten::_softmax'))]
    scopes = {}
    for event in events:
        if event.get('cat') != 'user_annotation' or not event['name'].startswith('vtc:'):
            continue
        counts = Counter(op['name'] for op in ops if op['pid'] == event['pid'] and op['tid'] == event['tid']
                         and event['ts'] <= op['ts'] and op['ts'] + op['dur'] <= event['ts'] + event['dur'])
        scopes[event['name']] = dict(counts)
    assert len(scopes) == 5 and all(scopes.values())
    return scopes


def completed_cases(root, observations):
    cases = {}
    for lane, budget, case in [
        ('bifocal', 576, 'length-scan-eager'),
        ('bifocal', 576, 'repeat-eager'),
        ('bifocal', 128, 'repeat-eager'),
        ('s2prune', 576, 'parity-eager'),
        ('s2prune', 576, 'crossed-backend-sdpa'),
        ('s2prune', 64, 'crossed-backend-sdpa'),
    ]:
        marker = root / lane / str(budget) / case / 'done.json'
        case_data, audit = accepted_case(marker, {'bifocal': 4, 's2prune': 5}[lane], observations)
        compact = {key: value for key, value in case_data.items()
                   if key not in ('rows', 'warmup', 'fixed_clean_1', 'rows_ms', 'isolated_projections')}
        compact.update(audit)
        if lane == 'bifocal':
            compact['backend'] = 'sdpa'
            # The path suffix and raw CLI field record the unused Qwen option.
            compact['ignored_qwen_backend_argument'] = case_data['backend']
        if 'fixed_clean_1' in case_data:
            compact['fixed_clean_1'] = case_data['fixed_clean_1']['metrics']
            trace = Path(audit['attempt_files']['first-token-trace.json']['path'])
            compact['profile']['scopes'] = attention_scopes(trace)
        if case == 'parity-eager':
            rows = case_data['rows']
            assert len(rows) == 15 and all(r['first_token'] == r['native_first_token'] for r in rows)
            compact['parity'] = {
                'questions': len(rows), 'greedy_matches': len(rows),
                **{field: max(r[field] for r in rows) for field in
                   ('decoder_logits_max_abs', 'full_model_logits_max_abs', 'hidden_max_abs')},
                **{field: max(max(max(pair) for pair in r[field]) for r in rows) for field in
                   ('decoder_kv_max_abs_per_layer', 'full_model_kv_max_abs_per_layer')},
            }
        if case.startswith(('repeat', 'crossed-backend')):
            old, _ = original_multi(root / 'original', lane, budget)
            assert len(case_data['rows']) == 100 and len(case_data['warmup']) == 10
            assert all(a['sample_id'] == b['sample_id'] for a, b in zip(
                old['rows'], case_data['rows'], strict=True))
            compact['first_token_matches_original'] = sum(a['clean']['output_ids'] == b['clean']['output_ids']
                for a, b in zip(old['rows'], case_data['rows'], strict=True))
        if case == 'length-scan-eager':
            compact['isolated_projections'] = {
                name: {length: cell['metrics'] for length, cell in lengths.items()}
                for name, lengths in case_data['isolated_projections'].items()
            }
        key = case.replace('-eager', '-sdpa') if lane == 'bifocal' else case
        cases[f'{lane}/{budget}/{key}'] = compact
    return cases


def backend_factorial(root):
    telemetry = (root / 'telemetry.jsonl', root / 'pinned-telemetry.jsonl')
    raw, audit = accepted_case(root / 's2prune/576/backend-factorial/done.json', 5, load_observations(telemetry))
    assert raw['sample_id'] == '11' and len(raw['arms']) == 8
    for arm, record in raw['arms'].items():
        assert len(record['selected']) == len(set(record['selected'])) == int(arm.split('/')[-1])
        assert len(record.pop('rows_ms')) == 15
    raw.update(audit, scheduling=slot_time(root), scheduling_evidence={
        p.name: evidence(p) for p in (*telemetry, root / 'scheduler.log', root / 's2prune.worker.log')
    })
    return raw


def slot_time(root):
    log = root / 'scheduler.log'
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[-1]['event'] == 'monitor-exit' and events[-1]['reason'] == 'queue-complete'
    active = {}
    seconds = Counter()
    for event in events:
        timestamp = datetime.fromisoformat(event['time'])
        if event['event'] in ('worker-start', 'worker-restart'):
            active[event['card']] = timestamp
        elif event['event'] == 'worker-released':
            seconds[event['card']] += (timestamp - active.pop(event['card'])).total_seconds()
    assert not active
    return dict(worker_slot_seconds_by_card=dict(seconds), first_dispatch=next(
        event['time'] for event in events if event['event'] == 'worker-start'),
        queue_closed=events[-1]['time'])


def baseline_slot_time(root, document):
    accepted = {
        method: sum(case['timing_gpu']['duration_s']
                    for budget in record['budgets'].values() for case in budget.values())
        for method, record in document['methods'].items()
    }
    prior_quality = {}
    for budget, card in [(576, 6), (64, 7)]:
        attempt, = (root / 'original/pope-quality-diagnostic' / str(budget)).glob('attempt-*')
        start = datetime.fromisoformat(read(attempt / 'start.json')['start'])
        end = datetime.fromisoformat(read(attempt / 'finish.json')['end'])
        prior_quality[card] = dict(seconds=(end - start).total_seconds(),
                                   start=evidence(attempt / 'start.json'), finish=evidence(attempt / 'finish.json'))
    repeat_log = root / 'original/recheck-s2-controller.log'
    begin, end = [datetime.fromisoformat(literal_eval(line)['time'])
                  for line in repeat_log.read_text().splitlines()]
    return dict(accepted_case_seconds_by_method=accepted, prior_quality_worker_by_card=prior_quality,
                s2prune_192_repeat_worker_seconds=(end - begin).total_seconds(),
                s2prune_192_repeat_log=evidence(repeat_log))


def audit_original_processes(root):
    cases = {}
    for method, expected in [('bifocal', 36), ('s2prune', 45)]:
        source = root / f'code-{method}'
        frozen = {}
        for line in (root / f'{method}-runner.sha256').read_text().splitlines():
            digest, filename = line.split()
            frozen[filename] = evidence(source / filename)
            assert frozen[filename]['sha256'] == digest
        arms = {}
        for marker in sorted((root / method).glob('*/*/done.json')):
            approval = read(marker)
            raw = Path(approval['evidence'])
            assert evidence(raw)['sha256'] == approval['sha256']
            data = read(raw)
            arm = arms.setdefault(str(data['budget']), {'probe': set(), 'formal': set(), 'count': 0})
            arm['probe' if data['mode'] == 'probe' else 'formal'].add(data['pid'])
            arm['count'] += 1
        assert sum(arm['count'] for arm in arms.values()) == expected
        for arm in arms.values():
            assert arm['count'] == 9 and len(arm['probe']) == 1 and arm['formal']
            assert arm['probe'].isdisjoint(arm['formal'])
            arm.update(probe=sorted(arm['probe']), formal=sorted(arm['formal']))
        cases[method] = dict(budgets=arms, frozen_sources=frozen)
    return cases


def profiler_recheck(root, original_followup, document):
    root = root.resolve()
    original = root / 'original'
    telemetry = (root / 'telemetry.jsonl', root / 'pinned-telemetry.jsonl')
    observations = load_observations(telemetry)
    processes = {}
    sources = {path.name: evidence(path) for path in sorted((root / 'runner-source').glob('*'))}
    prior_sources = {path.name: evidence(path) for path in sorted((root / 'prior-code').glob('*'))}

    def get(method, budget, case, activity):
        path = root / method / str(budget) / f'{case}-sdpa-{activity}/done.json'
        raw, proof = accepted_case(path, {'bifocal': 4, 's2prune': 5}[method], observations)
        expected = [sources[name]['sha256'] for name in ('followup.py', 'measure.py', 'adapters.py')]
        assert read(path)['signature'][6:9] == expected
        assert raw['activity'] == activity and raw['budget'] == budget
        assert raw['pid'] not in processes
        processes[raw['pid']] = dict(method=method, case=case, budget=budget, activity=activity, **proof)
        return raw, proof

    after, projection_timing = get('bifocal', 576, 'projections', 'timing')
    kernels, projection_profile = get('bifocal', 576, 'projections', 'profile')
    original_scan = original_followup['cases']['bifocal/576/length-scan-sdpa']
    projections = {}
    for name, arms in after['isolated_projections'].items():
        projections[name] = {}
        for length, raw in arms.items():
            assert len(raw['rows_ms']) == 40 and raw['metrics'] == stats(raw['rows_ms'])
            projections[name][length] = dict(after_isolation=raw['metrics'],
                                              before_isolation=original_scan['isolated_projections'][name][length],
                                              isolated_profile=kernels['isolated_projections'][name][length])
    original_scan['projection_timing_status'] = 'superseded_by_profiler_recheck'
    original_scan['length_scan_timing_status'] = 'accepted_before_first_cuda_profile'
    new = {}
    effects = {}
    for budget in (576, 64):
        raw, proof = get('s2prune', budget, 'crossed-backend', 'timing')
        profile, profile_proof = get('s2prune', budget, 'crossed-backend', 'profile')
        old_accepted = original_followup['cases'][f's2prune/{budget}/crossed-backend-sdpa']
        prior = read(Path(old_accepted['evidence']['path']))
        old_accepted['timing_status'] = 'superseded_profiler_preceded_timing'
        assert len(raw['rows']) == 100 and len(raw['warmup']) == 10 and 'metrics' not in profile
        paired = list(zip(raw['rows'], prior['rows'], strict=True))
        assert all(left['sample_id'] == right['sample_id'] for left, right in paired)
        agree = sum(left['clean']['output_ids'] == right['clean']['output_ids'] for left, right in paired)
        assert raw['probe']['selected_indices'] == profile['probe']['selected_indices']
        assert profile['decoder_profile']['operators']['aten::_scaled_dot_product_efficient_attention']['calls'] == 28
        assert stats([row['measured']['prefill_ms'] for row in raw['rows']]) == raw['metrics']['prefill_ms']
        assert stats([row['clean']['wall_ms'] for row in raw['rows']]) == raw['metrics']['ttft_ms']
        new[str(budget)] = dict(timing=raw['metrics'], profile=profile['decoder_profile'], timing_status='accepted',
                                prior_timing=prior['metrics'], paired_greedy_matches=agree,
                                accuracy=statistics.mean(row['score'] for row in raw['rows']),
                                timing_pid=raw['pid'], profiler_pid=profile['pid'],
                                timing_evidence=proof, profile_evidence=profile_proof)
        effects[str(budget)] = {}
        for activity in ('control', 'exposed'):
            data, exposed = get('s2prune', budget, 'profiler-effect', activity)
            assert data['exposed'] == (activity == 'exposed')
            steps = {}
            for name, phase in data['phases'].items():
                assert len(phase['rows']) == 12 and len(phase['warmup']) == 6
                assert all(row['sample_id'] == '11' for row in phase['rows'])
                assert stats([row['prefill_ms'] for row in phase['rows']]) == phase['metrics']
                steps[name] = dict(prefill_ms=phase['metrics'], ttft_ms=stats([r['wall_ms'] for r in phase['rows']]))
            effects[str(budget)][activity] = dict(phases=steps, use='causal_diagnostic_only', **exposed)

    policy, = (Path.home() / 'vtc-runs/fourier-llava').glob('*/separate-probe-policy.json')
    policy_data = read(policy)
    scheduling = slot_time(root)
    log = root / 'scheduler.log'
    events = [json.loads(line) for line in log.read_text().splitlines()]
    stale = []
    for event in events:
        if event['event'] == 'measurement-stopped-for-overlap':
            for pid in event['foreign_pids']:
                process = processes.get(pid)
                if process is None:
                    continue
                data = read(Path(process['evidence']['path']))
                end = data['end_unix_ns'] / 1e9
                seen = datetime.fromisoformat(event['time']).timestamp()
                if 0 <= seen - end < 2:
                    stale.append(dict(pid=pid, event=event, delta_after_completion_s=seen - end))
    return dict(original_formal_process_audit=audit_original_processes(original),
                retained_timing_scopes={
                    'original_81_items': 'separate_probe_and_formal_processes',
                    'bifocal_decoder_length_scan': 'all_timing_before_cuda_profile',
                    'bifocal_576_128_repeat': 'all_timing_before_cuda_profile',
                    's2prune_fixed_input_backend_factorial': 'all_timing_before_cuda_profile',
                    's2prune_native_qwen_parity': 'no_profiler',
                    's2prune_release_pope_quality_and_timing_crosscheck': 'no_profiler',
                    's2prune_192_clean64_repeat': 'no_profiler',
                },
                original_formal_accepted=document['expected_items'], s2prune_sdpa=new,
                s2prune_profiler_assay=effects, bifocal_projections=projections,
                bifocal_projection_timing=projection_timing, bifocal_projection_profile=projection_profile,
                processes=processes, stale_worker_reports=stale, scheduling=scheduling,
                rerun_sources=sources, prior_followup_sources=prior_sources,
                software_environment=read(root / 'software-environment-audit.json'),
                evidence={p.name: evidence(p) for p in (*telemetry, log, root / 'worker.sh',
                           root / 'bifocal.worker.log', root / 's2prune.worker.log',
                           root / 'software-environment-audit.json', root / 'python38-pip-resolution.log',
                           root / 'torch-cu121-elf.txt', root / 'torch-cu121-all-ptx.txt',
                           root / 'cuobjdump-version.txt', policy)},
                fourier_diagnostics={name: evidence(Path(record['path']))
                                     for name, record in policy_data['diagnosis'].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--update', type=Path, help='Existing RESULTS-GPU41-LATENCY.json')
    parser.add_argument('--sources-only', action='store_true')
    parser.add_argument('--profiler-root', type=Path, help='Verified profiler-isolation rerun directory')
    args = parser.parse_args()
    root = args.root.resolve()
    derived = source_audit(root / 'original')
    if not args.sources_only:
        telemetry = (root / 'telemetry.jsonl', root / 'pinned-telemetry.jsonl')
        derived.update(pope_full=quality(root),
                       cases=completed_cases(root, load_observations(telemetry)),
                       s2prune_fixed_input_backend_factorial=backend_factorial(root / 'backend-isolation'),
                       scheduling=slot_time(root),
                       scheduling_evidence={p.name: evidence(p) for p in
                           (*telemetry, root / 'scheduler.log', root / 'schedule-policy.json', root / 'worker.sh',
                            root / 'bifocal.worker.log', root / 's2prune.worker.log')},
                       recovered_attempt_errors=[evidence(path) for path in sorted(root.glob('*/*/*/attempt-*/error.txt'))])
    if args.update:
        document = read(args.update)
        profiler_root = args.profiler_root
        if profiler_root is None and 'profiler_recheck' in document:
            profiler_root = root.parent / 'profiler-recheck'
        if profiler_root and args.sources_only:
            parser.error('A profiler recheck update requires the complete source and result audit')
        derived['initial_round_gpu_accounting'] = baseline_slot_time(root, document)
        document['followup'] = derived
        if profiler_root:
            document['profiler_recheck'] = profiler_recheck(profiler_root, derived, document)
        temp = args.update.with_suffix('.tmp')
        temp.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temp.replace(args.update)
    else:
        print(json.dumps(derived, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
