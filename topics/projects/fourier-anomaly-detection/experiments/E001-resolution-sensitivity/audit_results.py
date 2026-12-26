"""Offline E001 cross-check. Reads signed-off stages only. No imports from the scorer."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics as st

STAGES = ('P1', 'P2a', 'P2b', 'P3')
LOCK = Path(__file__).parent / 'results/p0.lock.json'


def require(condition, *context):
    if not condition:
        raise ValueError(context)


def sha(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda: f.read(2**22), b''):
            h.update(block)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def lines(file):
    with file.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def tree(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}


def close(x, y):
    return x == y or (x is not None and y is not None and math.isclose(x, y, abs_tol=1e-10))


def check_rank(scores, labels):
    """Direct positive-vs-negative comparison, and AP at distinct positive thresholds."""
    pos = [s for i, s in scores.items() if labels[i]]
    neg = [s for i, s in scores.items() if not labels[i]]
    if not (pos and neg):
        return None, None
    auc = sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    ap = sum(count * sum(x >= t for x in pos) / sum(x >= t for x in scores.values())
             for t, count in Counter(pos).items()) / len(pos)
    return auc, ap


def predictions(jobs, spec):
    cat = spec['category']
    allowed = set(spec['queries'] + spec['cal'])
    scores, answers = defaultdict(dict), defaultdict(dict)
    for branch in ('vision', 'language'):
        if branch == 'language' and not spec['language']:
            continue
        for f in sorted(jobs['quality-' + branch].glob('*/' + cat + '/' + branch + '.jsonl')):
            for item in lines(f):
                i = item['id']
                require(i in allowed, 'foreign id', cat, i)
                if branch == 'vision':
                    for key, (value, _) in item['scores'].items():
                        require(i not in scores[key], 'duplicate', i, key)
                        scores[key][i] = value
                else:
                    key = item['arm'] + '.M.ref.lang'
                    require(i not in scores[key], 'duplicate', i, key)
                    answer = {'yes': 1, 'no': 0}.get(item['text'].strip().removesuffix('.').lower())
                    require(answer == item['answer'], 'parse mismatch', i, key)
                    answers[key][i] = answer
                    scores[key][i] = item['yes_logit'] - item['no_logit']
    return scores, answers


def check_class(spec, rows, scores, answers, report):
    cal, query = spec['cal'], spec['queries']
    cat = spec['category']
    labels = {i: int(rows[i]['mask_pixels'] > 0) for i in query}
    tiny = {i for i in query if 0 < rows[i]['mask_pixels'] * 400 < rows[i]['width'] * rows[i]['height']}
    normal = {i for i in query if not labels[i]}
    positive = set(query) - normal
    require(all(not rows[i]['label'] and rows[i]['role'] == 'cal' for i in cal), 'calibration leak')
    require(len(cal) >= 19 and len({rows[i]['group'] for i in cal}) == len(cal), 'bad calibration')
    require(all(labels[i] == rows[i]['label'] and (i in tiny) == rows[i]['tiny'] for i in query),
            'label disagreement', cat)
    primary = {a+'.M.ref.16' for a in 'LMHU'} | {a+'.M.ref.lang' for a in spec['language']}
    require(primary <= set(scores), 'missing primary arm')
    errors = {'threshold': {}, 'answer': {}}
    valid = 0
    for key, row in report['metrics'].items():
        if row['status'] != 'passed':
            require(key.startswith(('N.', 'Half.')), 'required arm missing', key)
            continue
        values = scores[key]
        optional = key.startswith(('N.', 'Half.'))
        ids = set(query).intersection(values)
        require(set(cal) <= values.keys() and (optional or ids == set(query)), cat, key, 'missing ids')
        rank = math.ceil(.95 * (len(cal) + 1))
        threshold = sorted(values[i] for i in cal)[rank-1]
        require(sorted(cal) == row['calibration']['ids'] and row['calibration']['threshold'] == threshold,
                'threshold', cat, key)
        alarm = {i for i in ids if values[i] > threshold}
        counts = row['counts']
        counts2 = dict(normal=len(normal & ids), positive=len(positive & ids), tiny=len(tiny & ids),
                       false_positives=len(normal & alarm), true_positives=len(positive & alarm),
                       tiny_detected=len(tiny & alarm), tiny_missed=len((tiny & ids)-alarm),
                       threshold_ties=sum(values[i] == threshold for i in ids),
                       normal_threshold_ties=sum(values[i] == threshold for i in normal & ids))
        auroc, ap = check_rank({i: values[i] for i in ids}, labels)
        metrics = dict(image_auroc=auroc, image_ap=ap)
        for name, points in [('tiny_recall', tiny), ('recall', positive), ('fpr', normal)]:
            group = points & ids
            metrics[name] = len(group & alarm) / len(group) if group else None
        errors['threshold'][key] = ((positive & ids) ^ alarm)
        if key in answers:
            wrong = {i for i in ids if answers[key][i] != labels[i]}
            errors['answer'][key] = wrong
            counts2.update(correct=len(ids)-len(wrong), invalid=sum(answers[key][i] is None for i in ids))
            metrics['balanced_accuracy'] = 1 - .5 * (len(normal & wrong)/len(normal)
                                                     + len(positive & wrong)/len(positive))
        else:
            px = row['pixel']
            require(px['positives'] == sum(rows[i]['mask_pixels'] for i in ids)
                    and px['pixels'] == sum(rows[i]['width'] * rows[i]['height'] for i in ids)
                    and close(px['ap'], row['pixel_ap']), 'pixel denominator', cat, key)
        require(all(counts[k] == v for k, v in counts2.items()), 'counts', cat, key)
        require(all(close(row[k], v) for k, v in metrics.items()), 'metrics', cat, key)
        valid += 1
    for name, pair in report['comparisons'].items():
        branch, contrast = name.split('/')
        if branch not in ('16', 'lang'):
            continue
        candidate, base = (a + '.M.ref.' + branch for a in contrast.split('-'))
        shared = set(scores[base]).intersection(scores[candidate], query)
        require(shared == set(pair['common_ids']), 'unpaired', name)
        for kind, results in pair['changes'].items():
            left, right = errors[kind][base], errors[kind][candidate]
            for subset, ids in [('all', shared), ('normal', shared & normal),
                                ('tiny', shared & tiny), ('positive', shared & positive)]:
                if not ids:
                    require(results[subset] is None, 'empty comparison')
                    continue
                change = results[subset]
                require(change['wrong_to_right'] == len(ids & (left-right))
                        and change['right_to_wrong'] == len(ids & (right-left))
                        and change['changed_groups'] == len({rows[i]['group'] for i in ids & (left ^ right)}),
                        'transition', cat, name, kind, subset)
    return valid


def check_gate(base, receipt, folder, prior, summary):
    lock = read(folder/'selection.lock.json')
    require(digest(lock) == receipt['lock_sha'] and sha(folder/'summary.json') == lock['development_sha']
            and lock['manifest'] == read(LOCK)['manifest_sha'] and lock['source_sha'] == prior['working_tree_hash']
            and lock['protocol_sha'] == prior['config_hash']
            and sha(base/'P2b/ap-probe.json') == receipt['ap_probe_sha'], 'lock binding')
    scores = summary['development']
    require(set(scores) == set('LMH'), 'incomplete development')
    for arm in 'LMH':
        for k in ('tiny_recall', 'fpr', 'pixel_ap'):
            values = [read(p)['metrics'][arm+'.M.ref.16'][k] for p in folder.glob('*/class.json')]
            require(len(values) == 7 and close(st.mean(v for v in values if v is not None), scores[arm][k]),
                    'development macro', arm, k)
        require(scores[arm]['p50'] == summary['timing']['vision'][arm]['p50'], 'wrong clock')
    eligible = [a for a, v in scores.items() if v['fpr'] <= scores['M']['fpr']+.020000000001
                and v['pixel_ap'] >= scores['M']['pixel_ap']-.020000000001]
    target = max(scores[a]['tiny_recall'] for a in eligible)-.020000000001
    best = min((scores[a]['p50'], scores[a]['rows'], a) for a in eligible if scores[a]['tiny_recall'] >= target)[2]
    require(best == lock['selected'] == summary['selection']['selected'], 'selection disagreement')
    return lock


def check_schedule(base, folder, stage, specs, run):
    """Bind any CPU partitioning to its validation and the same frozen inputs."""
    schedules = {p.parent.name: read(p) for p in folder.glob('*/schedule.json')}
    if not schedules:
        return None
    require(stage in ('P2b', 'P3') and set(schedules) == set(specs), 'schedule coverage')
    activation = next(iter(schedules.values()))['overlay']
    location = Path(activation['location'])
    proof = Path(activation['proof'])
    require(location.parent == base/'cpu-schedule' and read(location/'activation.json') == activation,
            'activation receipt')
    checks = read(proof/'verified.json')
    require(sha(proof/'verified.json') == activation['verification_sha']
            and checks['workers'] > 1 and checks['query_source'] == 'P1'
            and [c['mode'] for c in checks['checks']] == ['serial', 'parallel']
            and len({c['sha256'] for c in checks['checks']}) == 1, 'CPU equivalence')
    for c in checks['checks']:
        require(tree(proof/c['mode']) == c['files'], 'equivalence raw evidence', c['mode'])
    require(set(checks['overlay']) == {'parallel.sh', 'parallel_score.py'}
            and all(checks[k] == activation[k] for k in ('run_id', 'core', 'matrix', 'environment', 'overlay'))
            and checks['run_id'] == base.name and checks['core'] == run['working_tree_hash']
            and checks['matrix'] == run['config_hash'] and checks['environment'] == run['environment'],
            'schedule provenance')
    for path in (proof, location):
        require(all(sha(path/k) == v for k, v in checks['overlay'].items())
                and sha(path/'pip.freeze') == run['environment'], 'schedule snapshot', path)
    require(checks['raw_ledgers'] == {mode: sha(base/'P2b'/('quality-'+mode)/'passed.json')
                                      for mode in ('vision', 'language')}, 'equivalence inputs')
    starts = [read(p) for p in (base/'cpu-schedule').glob('*/activation.json')]
    allowed = activation['gpu_uuid']
    require(all(a['gpu_uuid'] == allowed for a in starts), 'execution device changed')
    cutoff = min(datetime.fromisoformat(a['start_utc']).timestamp() for a in starts)
    for path in (base/stage).glob('*/*/*/exit.json'):
        run_exit = read(path)
        if run_exit['start_unix'] >= cutoff or stage == 'P3':
            require(run_exit['uuid'] == allowed and path.parent.name == '0', 'GPU 0 restriction', path)
    for cat, rec in schedules.items():
        keys = [key for part in rec['partitions'] for key in part]
        require(rec['category'] == cat and rec['stage'] == stage and rec['overlay'] == activation
                and 1 <= rec['workers'] <= 6
                and sorted(keys) == sorted(read(folder/cat/'class.json')['metrics']),
                'schedule partition', cat)
    return dict(verification_sha=activation['verification_sha'], source=checks['overlay'],
                check_digest=checks['checks'][0]['sha256'], checks=checks['checks'][0]['records'],
                paired=checks['checks'][0]['pairs'], workers={k:r['workers'] for k,r in schedules.items()},
                activation=location.name, gpu_uuid=allowed)


def audit(base, through):
    p0, run, matrix = read(LOCK), read(base/'run.json'), read(base/'matrix.json')
    require(run['run_id'] == base.name and run['parent_run_ids'] == [p0['preflight_run']], 'run parent')
    require(sha(base/'matrix.json') == p0['files']['matrix.json'] and digest(matrix) == run['config_hash'],
            'matrix drift')
    require(sha(base/'pip.freeze') == p0['files']['pip.freeze'] == run['environment'], 'environment drift')
    require(digest(tree(base/'source')) == run['working_tree_hash'] and sha(base/'source/results/p0.lock.json')
            == sha(LOCK), 'source drift')
    manifest = Path(p0['manifest'])
    require(sha(manifest) == p0['manifest_sha'] == run['dataset_revision']['manifest'], 'input drift')
    rows = {r['id']: r for r in lines(manifest)}
    roles = defaultdict(set)
    for row in rows.values():
        roles[row['group']].add(row['role'])
    require(len(rows) == p0['samples'] and all(len(s) == 1 for s in roles.values()), 'group leak')
    stages = {}
    decisions = {}
    for stage in STAGES[:STAGES.index(through)+1]:
        root = base/stage
        receipt = read(root/'accepted.json')
        folder = root/receipt['scores']
        require(receipt['stage'] == stage and receipt['status'] == 'passed'
                and receipt['source_sha'] == run['working_tree_hash'] and receipt['protocol_sha'] == run['config_hash']
                and tree(folder) == receipt['files'], 'invalid stage', stage)
        jobs = {}
        for key, checksum in receipt['ledgers'].items():
            path = root/key/'passed.json'
            led = read(path)
            jobs[key] = path.parent/led['attempt']
            require(sha(path) == checksum and tree(jobs[key]) == led['files'], 'worker evidence', stage, key)
        summary = read(folder/'summary.json')
        if stage == 'P2b':
            decisions['lock'] = check_gate(base, receipt, folder, run, summary)
            decisions['development'] = summary['development']
        if stage == 'P3':
            require(summary['selected'] == decisions['lock']['selected'], 'holdout selection')
            locked_at = (base/'P2b/accepted.json').stat().st_mtime
            require(min(read(p)['start_unix'] for p in root.glob('*/*/*/exit.json')) > locked_at,
                    'confirm started before lock')
            decisions['confirm'] = summary['decisions']
        specs = matrix['stages'][stage]
        checks = {}
        for cat, spec in specs.items():
            require(all(rows[i]['role'] == ('confirm' if stage == 'P3' else 'dev')
                        for i in spec['queries']), 'split', cat)
            scores, answers = predictions(jobs, spec)
            checks[cat] = check_class(spec, rows, scores, answers, read(folder/cat/'class.json'))
        schedule = check_schedule(base, folder, stage, specs, run)
        stages[stage] = dict(scores=folder, jobs=jobs, specs=specs, report=summary, checks=checks,
                             receipt=receipt, schedule=schedule)
        print(stage, 'verified', sum(checks.values()), 'category × treatment × readout records', flush=True)
    if through == 'P3':
        complete = read(base/'complete.json')
        require(complete['stages'] == {s: sha(base/s/'accepted.json') for s in STAGES}
                and all(complete[k] == v for k, v in run.items()) and complete['status'] == 'passed'
                and close(complete['gpu_hours'], sum(read(p)['gpu_hours'] for p in base.glob('P*/*/*/*/exit.json'))),
                'completion or GPU accounting')
    return rows, matrix, stages, decisions


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('campaign', type=Path)
    cli.add_argument('--through', choices=STAGES, default='P3')
    args = cli.parse_args()
    audit(args.campaign, args.through)
