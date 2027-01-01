"""Read accepted timing attempts and emit latency and evidence tables on CPU."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from math import isfinite
from pathlib import Path


FIELDS = ('vis', 'type', 'loc')
MODULES = ('preprocess', 'vision', 'reference', 'match', 'select', 'adapter', 'hint', 'pack',
           'position', 'prefill', 'head', 'first')
BYTE_FIELDS = ('blocks', 'relations', 'mask', 'a')
QUESTION = ('group_id', 'view_id', 'question_id', 'visibility', 'field', 'llm_support_ids',
            'a_sha256', 'target', 'option_order', 'option_token_ids', 'prompt_sha256')
OUTPUT = ('first_id', 'pred', 'answer', 'logits', 'length', 'kq', 'kr', 'generated',
          'router_support_ids', 'idx', 'x', 'positions', 'raw', 'reference_bytes')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def signature(row, fields):
    return tuple(row[k] for k in fields)


def distribution(values):
    ordered = sorted(values)

    def percentile(q):
        i = (len(ordered)-1)*q
        lower = int(i)
        upper = min(lower+1, len(ordered)-1)
        return ordered[lower] + (i-lower)*(ordered[upper]-ordered[lower])

    return dict(p50=percentile(.50), p95=percentile(.95))


def check_segments(row, measured):
    stages = row['breakdown']
    require((stages is not None) == measured, 'unexpected stage breakdown')
    if not measured:
        return
    streams = stages['stream_ms']
    host = stages['host_ms']
    require(set(host) == set(streams) == set(MODULES), 'incomplete stage breakdown')
    wall = [*host.values(), stages['lead_ms'], stages['fence_ms']]
    require(all(isfinite(x) and x >= 0 for x in [*wall, *streams.values(), stages['span_ms']]),
            'invalid stage duration')
    require(abs(sum(wall)-row['ms']) < .001 and abs(sum(streams.values())-stages['span_ms']) < .005,
            'stage durations do not reconstruct request interval')
    require((stages['event_start_ns']-row['t0'])/1e6 == stages['lead_ms'], 'event start drift')


def check_bytes(sizes):
    require(set(sizes) == {*BYTE_FIELDS, 'total'} and
            all(type(x) is int and x >= 0 for x in sizes.values()) and
            sum(sizes[k] for k in BYTE_FIELDS) == sizes['total'], 'invalid reference bytes')


def check_request(row, arm, measured):
    k = arm['k']
    require(row['kq'] == k and row['kr'] == [16] and row['generated'] == 1 and row['length'] > k+16,
            'token budget or first-ID boundary')
    require(len(row['llm_support_ids']) == 1 and len(row['router_support_ids']) == len(arm['which']) and
            all(support_id == row['llm_support_ids'][0] for letter, support_id in
                zip(arm['which'], row['router_support_ids']) if letter == 'A'), 'support budget or A drift')
    require(len(row['idx']) == k and row['idx'] == sorted(set(row['idx'])) and
            0 <= row['idx'][0] <= row['idx'][-1] < 256, 'selected grid')
    tokens, options = row['option_token_ids'], row['option_order']
    require(0 <= row['target'] < len(tokens) == len(options) == len(row['logits']) and
            len(set(tokens)) == len(tokens) and all(isfinite(x) for x in row['logits']), 'invalid options or logits')
    if row['answer'] is not None:
        ix = tokens.index(row['first_id'])
        require(row['answer'] == options[ix] and row['logits'][ix] == max(row['logits']), 'greedy choice drift')
    require(isfinite(row['ms']) and row['ms'] > 0 and row['t0'] > 0, 'invalid request time')
    mem = row['mem']
    require(0 <= row['base'] <= mem['peak'] <= mem['reserved'] and
            0 <= mem['allocated'] <= mem['peak'], 'invalid memory counters')
    check_bytes(row['reference_bytes'])
    check_segments(row, measured)


def check_round(records, arms, round_id, objects, measured):
    names = list(arms)
    require(len(records) == len(names)*objects, f'wrong record count in round {round_id}')
    rows = {a:{} for a in names}
    prev_end = 0
    for i in range(objects):
        batch = records[i*len(names):(i+1)*len(names)]
        rotated = (i+round_id+1) % len(names)
        require([r['arm'] for r in batch] == names[rotated:]+names[:rotated], 'arm rotation drift')
        for order, row in enumerate(batch):
            require((row['round'], row['i'], row['order']) == (round_id, i, order), 'round or request order drift')
            require(signature(row, QUESTION) == signature(batch[0], QUESTION), 'paired question or A drift')
            require(row['t0'] >= prev_end, 'overlapping request times')
            check_request(row, arms[row['arm']], measured)
            prev_end = row['t0']+round(row['ms']*1e6)
            rows[row['arm']][i] = row
    first = rows[names[0]].values()
    require(len({r['group_id'] for r in first}) == len({r['view_id'] for r in first}) ==
            len({r['question_id'] for r in first}) == objects, 'duplicate object or question')
    if round_id >= 0:
        counts = Counter((r['visibility'], r['field']) for r in first)
        require(counts == {(s,f):n for s,n in [('visible',32),('normal',16),('invisible',16)] for f in FIELDS},
                'wrong dev1 strata or question counts')
    return rows


def read_bank(worker, policy):
    bank = worker/'bank.json'
    require(bank.exists() == (policy != 'cold'), 'unexpected bank record')
    if policy == 'cold':
        return None
    record = read(bank)
    require(record['policy'] == policy and record['storage'] == ('cpu' if policy == 'upload' else 'cuda:0'),
            'bank storage drift')
    refs = record['references']
    require(len(refs) == record['count'] == len({r['view'] for r in refs}) and
            sum(r['a_bytes'] > 0 for r in refs) == record['a_count'], 'bank reference count')
    totals = Counter()
    for ref in refs:
        sizes = dict(**ref['cache'], a=ref['a_bytes'], total=ref['bytes'])
        check_bytes(sizes)
        totals.update(sizes)
    require(totals['total'] == record['bytes'], 'bank allocation bytes')
    return dict(views=record['count'], a_views=record['a_count'], storage=record['storage'],
                wall_s=record['wall_s'], bytes=dict(totals), build_peak=record['mem']['peak'],
                per_view={key:distribution([r['a_bytes'] if key == 'a' else r['cache'][key] for r in refs])
                          for key in BYTE_FIELDS})


def read_worker(worker, config):
    resolved = read(worker/'resolved.json')
    job = resolved['job']
    policy, measured = job['policy'], job['stages']
    done = read(worker/'done.json')
    receipt = read(worker/'dispatch.json')
    host = read(worker/'host.json')
    require(receipt['accepted'] and receipt['rc'] == 0 and not (worker/'error.json').exists(), 'worker failed')
    require(resolved['parent_config'] == digest(worker.parent/'config.json'), 'attempt config digest mismatch')
    require(resolved['uuid'] == host['device']['uuid'] == done['device_end']['uuid'] and
            len(host['device']['pids']) == 1 and host['device']['pids'] == done['device_end']['pids'],
            'GPU identity or endpoint process mismatch')
    require(policy in ('resident','upload','cold') and isinstance(measured,bool) and
            (not measured or policy == 'resident') and done['policy'] == policy and done['stages'] == measured and
            done['cache_hits'] == done['cache_writes'] == 0, 'timing policy or vision cache drift')
    arms = {a['name']:a for a in read(worker/'arms.json')}
    require(list(arms) and [a['name'] for a in job['arms']] == list(arms) and done['arms'] == len(arms), 'arm manifest')
    for spec in job['arms']:
        require(all(arms[spec['name']][k] == spec[k] for k in ('mode','which','k') if k in spec), 'arm spec drift')
    repeats = 3 if policy == 'resident' and not measured else 1
    records = lines(worker/'requests.jsonl')
    warmup = lines(worker/'warmup.jsonl')
    require(len(records) == done['requests'] == repeats*192*len(arms) and done['repeats'] == repeats and
            len(warmup) == done['warmup'] == 16*len(arms), 'request or warmup denominator')
    warmed = check_round(warmup, arms, -1, 16, measured)
    step = 192*len(arms)
    rounds = [check_round(records[i*step:(i+1)*step], arms, i, 192, measured) for i in range(repeats)]
    warm_ids = {r['group_id'] for r in warmed[next(iter(arms))].values()}
    require(warm_ids.isdisjoint(r['group_id'] for r in rounds[0][next(iter(arms))].values()), 'warmup overlap')
    for r0, rx in zip(rounds, rounds[1:]):
        for name in arms:
            require(all(signature(r0[name][i], QUESTION+OUTPUT) == signature(rx[name][i], QUESTION+OUTPUT)
                        for i in r0[name]), f'quality or input drift on round replay for {name}')
    files = ('requests.jsonl', 'warmup.jsonl', 'arms.json', 'host.json', 'done.json', 'resolved.json', 'dispatch.json')
    if policy != 'cold':
        files += ('bank.json',)
    return dict(path=worker, label=f'{config["run_id"]}/attempt-{config["attempt"]:02d}/{worker.name}',
                policy=policy, measured=measured, device=host['device'],
                protocol={k:host[k] for k in ('qwen','torch','cuda','bf16','attention','side','taps')},
                e001=config['e001'], manifests=config['manifests'], arms=arms, rounds=rounds,
                bank=read_bank(worker, policy), hashes={name:digest(worker/name) for name in files})


def load(attempts):
    workers = []
    for root in attempts:
        config = read(root/'config.json')
        require(read(root/'dispatch.json')['passed'], f'dispatch failed: {root}')
        timing = [w for w in sorted(root.glob('worker-*')) if read(w/'resolved.json')['job']['module'] == 'timing']
        require(timing, f'no timing workers: {root}')
        workers.extend(read_worker(w, config) for w in timing)
    require(len({w['path'].resolve() for w in workers}) == len(workers), 'duplicate timing attempts')
    return workers


def compare_runs(workers):
    checks = []
    for a, b in combinations(workers, 2):
        require(a['device']['uuid'] == b['device']['uuid'], 'timing comparisons require the same GPU UUID')
        require(a['protocol'] == b['protocol'] and a['e001'] == b['e001'], 'measurement protocol drift')
        for manifest in a['manifests'].keys() & b['manifests'].keys():
            require(a['manifests'][manifest] == b['manifests'][manifest], f'manifest drift: {manifest}')
        first_a, first_b = a['rounds'][0], b['rounds'][0]
        qa = first_a[next(iter(first_a))]
        qb = first_b[next(iter(first_b))]
        require(all(signature(qa[i], QUESTION) == signature(qb[i], QUESTION) for i in qa), 'cross-run dev1 or A drift')
        shared = sorted(a['arms'].keys() & b['arms'].keys())
        for name in shared:
            require(a['arms'][name] == b['arms'][name], f'configuration drift for arm {name}')
            require(all(signature(first_a[name][i], OUTPUT) == signature(first_b[name][i], OUTPUT) for i in qa),
                    f'cross-run quality or input drift for {name}: {a["label"]} / {b["label"]}')
        checks.append(dict(left=a['label'], right=b['label'], questions=len(qa),
                           shared_arms=shared, exact_outputs=len(shared)*len(qa)))
    return checks


def comparisons(arms, custom):
    if custom:
        return [(ref, name) for ref in custom if ref in arms for name in arms if name != ref]
    # P5 is also deployed on R2. Compare the same router before and after the head.
    def same_direction_family(ref, name):
        if name == ref + '_centered' and ref.endswith('_p5_peak'):
            return True
        return ref.endswith('.r2_ab') and name.startswith(ref.split('.')[0]+'.t2_r2_p5_')
    return [(ref, name) for ref, baseline in arms.items() for name, arm in arms.items()
            if name != ref and (baseline['mode'] == 'full' or same_direction_family(ref,name) or
               (baseline['mode'] == 'wide' and baseline['head'] is None and baseline['position'] == 'p0' and
                baseline['which'] in ('A','AB') and arm['k'] == baseline['k']))]


def summarize(workers, baselines=()):
    seen = {name for worker in workers for name in worker['arms']}
    require(set(baselines) <= seen, 'baseline arm absent from supplied attempts')
    checks = compare_runs(workers)
    result = []
    for worker in workers:
        arms = worker['arms']
        timing, paired, stages, quality = [], [], [], []
        for round_id, rows in enumerate(worker['rounds']):
            for arm, items in rows.items():
                sample = list(items.values())
                timing.append(dict(round=round_id, arm=arm, n=len(sample),
                                   ms=distribution([r['ms'] for r in sample]),
                                   base_bytes=max(r['base'] for r in sample),
                                   peak_bytes=max(r['mem']['peak'] for r in sample),
                                   peak_extra_bytes=max(r['mem']['peak']-r['base'] for r in sample),
                                   reserved_bytes=max(r['mem']['reserved'] for r in sample),
                                   reference_bytes={k:max(r['reference_bytes'][k] for r in sample)
                                                    for k in (*BYTE_FIELDS,'total')}))
                if worker['measured']:
                    for module in MODULES:
                        stages.append(dict(round=round_id, arm=arm, module=module,
                                           **{clock:distribution([r['breakdown'][clock][module] for r in sample])
                                              for clock in ('host_ms','stream_ms')}))
                    for key in ('lead_ms','fence_ms'):
                        stages.append(dict(round=round_id, arm=arm, module=key.removesuffix('_ms'),
                                           host_ms=distribution([r['breakdown'][key] for r in sample]), stream_ms=None))
                if round_id == 0:
                    quality.append(dict(arm=arm, n=len(sample), invalid=sum(r['answer'] is None for r in sample),
                                        correct=sum(r['answer'] == r['option_order'][r['target']] for r in sample),
                                        exact_repeat_requests=len(sample)*(len(worker['rounds'])-1)))
            for ref, arm in comparisons(arms, baselines):
                diffs = [rows[arm][i]['ms']-rows[ref][i]['ms'] for i in rows[arm]]
                paired.append(dict(round=round_id, arm=arm, versus=ref, n=len(diffs), delta_ms=distribution(diffs)))
        result.append(dict(attempt=str(worker['path']), label=worker['label'], policy=worker['policy'],
                           instrumented=worker['measured'], device=worker['device'], protocol=worker['protocol'],
                           hashes=worker['hashes'], bank=worker['bank'], arms=arms,
                           timing=timing, paired=paired, modules=stages, quality=quality))
    return dict(timing_workers=result, cross_run_checks=checks)


def markdown(report):
    def table(headers, rows):
        return ['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |',
                *('| '+' | '.join(map(str, row))+' |' for row in rows), '']

    def quantile(stat):
        return f'{stat["p50"]:.3f} / {stat["p95"]:.3f}' if stat is not None else '—'

    output = ['# E003 · First-ID latency', '',
              'Samples start with decoded RGB and end once the first greedy token ID is available to the host.',
              'Milliseconds use linear P50/P95. Paired values subtract the baseline within the same object and round.',
              'The module tables use an isolated instrumented process. CUDA stream spans can include host-side gaps.',
              'Request reference bytes count unique logical tensors used. For upload, these are also the payload bytes.', '']
    for worker in report['timing_workers']:
        device = worker['device']
        label = worker['label']
        policy = worker['policy']
        stage = ', instrumented' if worker['instrumented'] else ''
        output += [f'## {label}', '', f'{policy}{stage} · {device["name"]} · `{device["uuid"]}`', '',
                   f'Evidence `{worker["attempt"]}` · requests SHA-256 `{worker["hashes"]["requests.jsonl"]}`', '']
        output += table(('Round','Arm','N','P50 / P95 ms','Max base / peak / extra / reserved B',
                         'Max used ref B blocks / relations / mask / A / total'),
                        ((r['round'],r['arm'],r['n'],quantile(r['ms']),
                         ' / '.join(str(r[k]) for k in ('base_bytes','peak_bytes','peak_extra_bytes','reserved_bytes')),
                         ' / '.join(str(r['reference_bytes'][k]) for k in (*BYTE_FIELDS,'total')))
                         for r in worker['timing']))
        output += table(('Arm','Correct / N','Invalid','Exact repeat requests'),
                        ((r['arm'], f'{r["correct"]} / {r["n"]}',r['invalid'],r['exact_repeat_requests'])
                         for r in worker['quality']))
        if worker['paired']:
            output += table(('Round','Arm','Baseline','N','Paired P50 / P95 ms'),
                            ((r['round'],r['arm'],r['versus'],r['n'],quantile(r['delta_ms'])) for r in worker['paired']))
        if worker['bank']:
            bank = worker['bank']
            output += table(('Bank storage','Views / A views','Build s','Peak GPU B',
                             'Bank B blocks / relations / mask / A / total'),
                            [(bank['storage'],f'{bank["views"]} / {bank["a_views"]}',f'{bank["wall_s"]:.3f}',
                              bank['build_peak'], ' / '.join(str(bank['bytes'][k]) for k in (*BYTE_FIELDS,'total')))])
        if worker['modules']:
            output += table(('Round','Arm','Module','Host P50 / P95 ms','CUDA stream P50 / P95 ms'),
                            ((r['round'],r['arm'],r['module'],quantile(r['host_ms']),quantile(r['stream_ms']))
                             for r in worker['modules']))
    if report['cross_run_checks']:
        output += ['## Cross-attempt consistency', '']
        output += table(('Left','Right','Matched questions and A','Shared arms','Exact outputs'),
                        ((r['left'],r['right'],r['questions'],', '.join(r['shared_arms']) or '—',r['exact_outputs'])
                         for r in report['cross_run_checks']))
    return '\n'.join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', nargs='+', type=Path, help='accepted dispatch attempt directories')
    parser.add_argument('--baseline', action='append', default=[], metavar='ARM',
                        help='paired baseline arm, repeatable (default Full, unmodified Wide A/AB and matched P5 controls)')
    parser.add_argument('--format', choices=['markdown','json'], default='markdown')
    args = parser.parse_args()
    try:
        report = summarize(load(args.attempt), args.baseline)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Timing evidence rejected: {exc}\n')
    if args.format == 'json':
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    else:
        print(markdown(report))


if __name__=='__main__':
    main()
