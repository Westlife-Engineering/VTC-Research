"""Read back timing, sample, cache and GPU evidence and produce a compact summary."""
import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import math
from pathlib import Path
import statistics

from occupancy import load_observations, overlapping_applications

BUDGETS = {'bifocal': (576, 128, 192, 64), 's2prune': (576, 64, 192, 128, 32)}
ITEMS = (('probe', 64), ('multi', 1), ('continuous', 1),
         *((mode, n) for n in (1, 16, 64) for mode in ('clean', 'segments')))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-7), (actual, expected)


def check_stats(values, stats, blocks=False):
    assert all(math.isfinite(value) and value >= 0 for value in values)
    close(statistics.fmean(values), stats['mean'])
    close(statistics.median(values), stats['median'])
    close(sorted(values)[math.ceil(.9 * len(values)) - 1], stats['p90'])
    if blocks:
        for i, expected in enumerate(stats['blocks_25_median']):
            close(statistics.median(values[i * 25:(i + 1) * 25]), expected)


def flops_estimate(method, lengths):
    # Logical causal QK/AV, Q/K/V/O projections and three SwiGLU matrices.
    # Uses 2 FLOPs per MAC and excludes image tower, selection and LM head.
    hidden, intermediate, kv_width = (4096, 11008, 4096) if method == 'bifocal' else (3584, 18944, 512)
    return sum(2 * n * hidden * (2 * hidden + 2 * kv_width) +
               6 * n * hidden * intermediate + 2 * hidden * n * (n + 1)
               for n in lengths) / 1e12


def telemetry(root):
    by_gpu = {}
    with (root / 'telemetry.jsonl').open() as source:
        for line in source:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                # The live scheduler can be between writes at the end of the file.
                if not line.endswith('\n'):
                    break
                raise
            for gpu in data['gpus']:
                times, rows = by_gpu.setdefault(gpu['uuid'], ([], []))
                times.append(gpu['timestamp'])
                rows.append(gpu)
    return by_gpu


def check_gpu(data, observations):
    times, rows = observations[data['gpu_uuid']]
    start = data['start_unix_ns'] / 1e9
    end = data['end_unix_ns'] / 1e9
    left = bisect_left(times, start)
    right = bisect_right(times, end)
    window = rows[left:right]
    for gpu in window:
        assert all(p['pid'] == data['pid'] for p in gpu['apps']), (data['mode'], gpu)
    duration = end - start
    if duration >= 3:
        assert window and left > 0, (data['mode'], duration)
        gaps = [b - a for a, b in zip([start, *times[left:right]], [*times[left:right], end])]
        assert max(gaps) < 5, (data['mode'], max(gaps))
    if not window:
        return dict(frames=0, duration_s=duration)
    compute = [gpu for gpu in window if gpu['utilization_pct'] > 0]
    return dict(frames=len(window), duration_s=duration,
                peak_used_mib=max(x['used_mib'] for x in window),
                temperature_median_c=statistics.median(x['temperature_c'] for x in window),
                sm_clock_active_median_mhz=statistics.median(x['sm_mhz'] for x in compute) if compute else None)


def check_case(data, rows, fixed_id):
    mode, length = data['mode'], data['length']
    stats = data['metrics']
    if mode == 'multi':
        for records, expected in ((data['warmup'], rows[:10]), (data['rows'], rows[10:])):
            assert [r['sample_id'] for r in records] == [r['id'] for r in expected]
            for row in records:
                clean, measured = row['clean'], row['measured']
                assert clean['output_ids'] == measured['output_ids'] and len(clean['output_ids']) == 1
                assert clean['text_tokens'] == measured['text_tokens'] and clean['text_tokens'] > 0
                assert 0 <= row['score'] <= 1
        check_stats([r['clean']['wall_ms'] for r in data['rows']], stats['ttft_ms'])
        check_stats([r['measured']['prefill_ms'] for r in data['rows']], stats['prefill_ms'])
        return dict(score=statistics.fmean(r['score'] for r in data['rows']))
    assert len(data['warmup']) == 20 and len(data['rows']) == 100
    first = data['rows'][0]['output_ids']
    assert len(first) == length
    for row in data['warmup'] + data['rows']:
        assert row['sample_id'] == fixed_id
        assert row['output_ids'] == first and row['text_tokens'] > 0
        if mode == 'segments':
            close(row['segment_sum_ms'], row['wall_ms'])
            close(sum(row['segments_ms'].values()), row['wall_ms'])
            close(row['attributed_ms'] + row['segments_ms']['unattributed'], row['wall_ms'])
    for key, value in stats.items():
        if key == 'segments_ms':
            for name, metric in value.items():
                check_stats([r[key][name] for r in data['rows']], metric)
        else:
            check_stats([r[key] for r in data['rows']], value, blocks=True)
    return dict(output_ids=first)


def verify_journal(path, data):
    with path.open() as stream:
        journal = [json.loads(line) for line in stream]
    all_rows = data['warmup'] + data['rows']
    if data['mode'] == 'multi':
        series = [('clean', [row['clean'] for row in all_rows]),
                  ('multi-prefill', [row['measured'] for row in all_rows])]
    else:
        series = [(data['mode'], all_rows)]
    expected = [dict(series=name, index=index, **row)
                for name, rows in series for index, row in enumerate(rows)]
    assert journal == expected, path
    assert all(entry['start_unix_ns'] <= entry['end_unix_ns'] for entry in journal), path
    return digest(path)


def audit(root):
    observations = telemetry(root)
    focused = load_observations((root / 'pinned-telemetry.jsonl',))
    output = {}
    missing = []
    for method, budgets in BUDGETS.items():
        folder = root / f'{method}-samples'
        samples = read(folder / 'manifest.json')
        rows = samples['rows']
        assert len(rows) == len({r['id'] for r in rows}) == 110
        for row in rows:
            assert row['sha256'] == digest(folder / row['image_file'])
        fixed_id = rows[10]['id']
        method_record = output[method] = dict(
            samples_sha256=digest(folder / 'manifest.json'), sample_ids=[r['id'] for r in rows],
            split=samples['split'], fixed_sample_id=fixed_id, budgets={})
        pin = root / f'{method}.gpu'
        if pin.exists():
            method_record['gpu_uuid'] = pin.read_text().strip()
        for budget in budgets:
            arm = root / method / str(budget)
            summary = method_record['budgets'][str(budget)] = {}
            for mode, n in ITEMS:
                name = f'{mode}-{n}'
                done = arm / name / 'done.json'
                if not done.exists():
                    if not (arm / 'probe-oom').exists() and not (arm / 'formal-oom').exists():
                        missing.append(f'{method}/{budget}/{name}')
                    continue
                record = read(done)
                evidence = Path(record['evidence'])
                assert digest(evidence) == record['sha256']
                data = read(evidence)
                assert (data['method'], data['budget'], data['mode'], data['length']) == (method, budget, mode, n)
                assert data['gpu_uuid'] == method_record['gpu_uuid']
                assert data['peak']['reserved_bytes'] >= data['peak']['allocated_bytes'] > 0
                resources = check_gpu(data, observations)
                assert not overlapping_applications(data, focused), evidence
                common = dict(evidence=str(evidence), sha256=record['sha256'], timing_gpu=resources,
                              peak_pytorch=data['peak'], gpu_index=data['gpu_index'])
                if mode == 'probe':
                    total_text = data['text_tokens']
                    assert data['logits_finite'] and data['kv_devices'] == ['cuda:0']
                    visual = ([576] * 32 if budget == 576 else [budget * 7 // 4] * 16 + [budget // 4] * 16) \
                        if method == 'bifocal' else [576] + [budget] * 27
                    assert data['visual_lengths'] == visual
                    kv = visual if method == 'bifocal' else [budget] * 28
                    assert data['kv_lengths'] == [v + total_text for v in kv]
                    expected_dtype = 'torch.float16' if method == 'bifocal' else 'torch.bfloat16'
                    assert data['dtype'] == expected_dtype and data['kv_dtypes'] == [expected_dtype]
                    assert data['attn_backend'] == ('sdpa' if method == 'bifocal' else 'eager')
                    assert len(data['generated_ids']) == 1 and len(data['length64_ids']) == 64
                    assert data['generated_ids'] == data['length64_ids'][:1]
                    probe_fields = ('visual_lengths', 'kv_lengths', 'kv_bytes', 'visual_kv_bytes', 'text_tokens',
                                    'attention_operators', 'attn_backend', 'vision_backend', 'length64_peak')
                    summary[name] = dict(common, **{key: data[key] for key in probe_fields},
                                         flops_T_estimate=flops_estimate(method, [v + total_text for v in visual]))
                    probe_ids = data['length64_ids']
                else:
                    details = check_case(data, rows, fixed_id)
                    journal = evidence.with_name('raw-events.jsonl')
                    details['raw_events_sha256'] = verify_journal(journal, data)
                    summary[name] = dict(common, metrics=data['metrics'], **details)
                    if mode == 'multi':
                        assert data['rows'][0]['clean']['output_ids'] == probe_ids[:1]
                    else:
                        assert details['output_ids'] == probe_ids[:n], (method, budget, mode, n)
            oom = sorted(arm.glob('oom-*.json'))
            if oom:
                summary['oom_attempts'] = [dict(path=str(p), sha256=digest(p), **read(p)) for p in oom]
    return {'methods': output, 'missing': missing, 'complete': not missing,
            'expected_items': sum(len(ITEMS) * len(rows) for rows in BUDGETS.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    result = audit(args.root)
    output = args.root / ('partial-summary.json' if args.partial else 'summary.json')
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{output} complete={result["complete"]} missing={len(result["missing"])}')
    if result['missing'] and not args.partial:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
