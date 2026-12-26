"""Local campaign driver. No scheduler, background work or polling for free cards."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from .assets import EXPERIMENT, ROOT, HOME, MODEL_SHA, REAL_SHA, sha, dump, verify_assets
from .data import read_manifest
from .devices import idle_cards
from .evaluate import read, summarize_stage, collect, timing_records, probe_ap
from .protocol import STAGES, digest, resolve, verify_gate

LOCK = EXPERIMENT / 'results/p0.lock.json'
SOURCE = EXPERIMENT / 'fad'


def new_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-gpu41-') + uuid4().hex


def hashes(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def source_state():
    files = [*sorted(SOURCE.glob('*.py')), EXPERIMENT / 'run.sh', LOCK]
    return {str(p.relative_to(EXPERIMENT)): sha(p) for p in files}


def verified():
    info = read(LOCK)
    check = HOME / 'p0' / info['preflight_run'] / 'check'
    frozen = HOME / 'p0' / info['data_run'] / 'frozen'
    if sha(check / 'accepted.json') != info['accepted_sha'] or sha(frozen / 'lock.json') != info['data_lock_sha']:
        raise RuntimeError('P0 receipt changed')
    receipt = read(check / 'accepted.json')
    if any(info[k] != v for k, v in receipt.items()):
        raise RuntimeError('P0 receipt differs from checked-in lock')
    for root, index in [(frozen, read(frozen / 'lock.json')['sha256']), (check, info['files']), (SOURCE, info['code'])]:
        for name, expected in index.items():
            if sha(root / name) != expected:
                raise RuntimeError(f'P0 drift: {root / name}')
    rows = read_manifest(info['manifest'], info['manifest_sha'])
    config = read(check / 'matrix.json')
    if resolve(rows) != config or verify_assets() != read(check / 'assets.json'):
        raise RuntimeError('Resolved inputs changed since preflight')
    freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'])
    if hashlib.sha256(freeze).hexdigest() != info['files']['pip.freeze']:
        raise RuntimeError('Environment drift since P0')
    print('P0 verified', len(rows), 'images, matrix', sha(check / 'matrix.json'), flush=True)
    return config, {row['id']: row for row in rows}, freeze


def snapshot(path, config, freeze, parent, kind):
    path.mkdir(parents=True)
    (path / 'pip.freeze').write_bytes(freeze)
    for name in source_state():
        target = path / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EXPERIMENT / name, target)
    (path / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT))
    dump(path / 'matrix.json', config)
    conf = dict(experiment_id='E001', topic='fourier-anomaly-detection', run_id=path.name, kind=kind,
                parent_run_ids=[parent], git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,
                    text=True).strip(), working_tree_hash=digest(hashes(path / 'source')),
                snapshot_uri=str(path / 'source'), config_hash=digest(config), artifact_uri=str(path),
                model_revision=MODEL_SHA, dataset_revision=dict(real=REAL_SHA, manifest=read(LOCK)['manifest_sha']),
                hardware='gpu41, dynamic RTX 3090 UUIDs in per-worker task.json', environment=sha(path / 'pip.freeze'),
                evaluator_revision=sha(SOURCE / 'evaluate.py'), command=shlex.join(['./run.sh', *sys.argv[1:]]))
    dump(path / 'run.json', conf)
    return conf


def work_items(matrix, rows, count, kind):
    """Round-robin DP by disjoint ID, or a single serial timing process."""
    partitions = [[] for _ in range(count)]
    offset = 0
    for spec in matrix.values():
        ids = spec['cal'] + spec['queries'] if kind == 'quality' else spec['timed']
        if kind == 'probe':
            ids = spec['queries'][:1]
        for slot in range(min(count, len(ids))):
            chosen = ids[slot::count]
            required = chosen + list(spec['refs'].values())
            # No GT, class label or lighting metadata is sent into the image scoring path.
            fields = ('id', 'dataset', 'width', 'height', 'image_path', 'image_member', 'file_sha256', 'rgb_sha256')
            inputs = {i: {k: rows[i][k] for k in fields} for i in required}
            partitions[(slot + offset) % count].append(dict(spec=spec, rows=inputs, ids=chosen))
        offset += len(ids)
    return partitions


def launch(task, directory):
    directory.mkdir()
    task_file = directory / 'task.json'
    dump(task_file, task)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=task['card']['uuid'], FAD_PARENT_PID=str(os.getpid()))
    command = [sys.executable, '-u', '-m', 'fad.worker', str(task_file)]
    t0 = time.time()
    with (directory / 'worker.log').open('x') as log:
        result = subprocess.run(command, cwd=EXPERIMENT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time()-t0
    record = dict(command=shlex.join(command), uuid=task['card']['uuid'], start_unix=t0, elapsed_s=elapsed,
                  gpu_hours=elapsed/3600, code=result.returncode, task_sha=sha(task_file))
    dump(directory / 'exit.json', record)
    if result.returncode:
        raise RuntimeError(f"Worker failed, see {directory/'worker.log'}")
    return directory


def jobs_for(stage):
    if stage == 'P2b':
        yield 'probe', 'vision'
        yield 'probe', 'language'
    yield 'quality', 'vision'
    if stage in ('P2b', 'P3'):
        yield 'quality', 'language'
    if stage != 'P1':
        for kind in ('timing', 'profile'):
            for mode in (['vision'] if stage == 'P2a' else ['vision', 'first', 'generate']):
                yield kind, mode


def publish(path, value):
    # Commit receipts only after serialization succeeds, without replacing any existing receipt.
    temp = path.with_suffix('.' + uuid4().hex + '.tmp')
    try:
        dump(temp, value)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_jobs(path):
    receipt = read(path / 'passed.json')
    root = path / receipt['attempt']
    if hashes(root) != receipt['files']:
        raise RuntimeError(f'Evidence drift at {root}')
    return group_jobs(root)


def group_jobs(root):
    groups = defaultdict(list)
    for task in sorted(root.glob('*/task.json')):
        for unit in read(task)['work']:
            groups[unit['spec']['category']].append(task.parent / unit['spec']['category'])
    return dict(groups)


def validate_attempt(kind, mode, attempt, matrix, jobs):
    groups = group_jobs(attempt)
    if set(groups) != set(matrix):
        raise ValueError('Category partition incomplete')
    for category, spec in matrix.items():
        dirs = groups[category]
        if kind == 'quality':
            collect(spec, dirs, mode)
        elif kind == 'timing':
            branch = 'vision' if mode == 'vision' else 'language'
            predictions, _ = collect(spec, jobs['quality-'+branch][category], branch)
            timing_records(spec, mode, dirs[0], predictions)
        elif kind == 'profile':
            for arm in read(dirs[0]/'timing.json')['arms']:
                if not read(dirs[0]/f'profile-{arm}.json')['kernels']:
                    raise ValueError('Missing kernel evidence')
        elif not (dirs[0]/('largest.json' if mode == 'vision' else 'positions.json')).is_file():
            raise ValueError('Missing P2b probe')


def accepted(folder, stage, record):
    receipt = read(folder/'accepted.json')
    scores = folder/receipt['scores']
    if (receipt['stage'] != stage or receipt['status'] != 'passed' or hashes(scores) != receipt['files']
            or receipt['protocol_sha'] != record['config_hash'] or receipt['source_sha'] != record['working_tree_hash']):
        raise ValueError('Altered or incompatible stage receipt')
    expected = {k+'-'+m for k,m in jobs_for(stage)}
    if set(receipt['ledgers']) != expected:
        raise ValueError('Incomplete set of jobs')
    for key, expected_sha in receipt['ledgers'].items():
        if sha(folder/key/'passed.json') != expected_sha:
            raise ValueError('Altered prediction receipt')
        load_jobs(folder/key)
    if stage == 'P2b':
        lock = read(scores/'selection.lock.json')
        if (digest(lock) != receipt['lock_sha'] or lock['development_sha'] != sha(scores/'summary.json')
                or lock['manifest'] != read(LOCK)['manifest_sha'] or lock['selected'] != read(scores/'summary.json')['selection']['selected']):
            raise ValueError('Development selection is not bound to the accepted evidence')
        if sha(folder/'ap-probe.json') != receipt['ap_probe_sha']:
            raise ValueError('AP probe receipt changed')
    return receipt


def dispatch(directory, stage, matrix, rows):
    jobs = {}
    clock_card = None
    for kind, mode in jobs_for(stage):
        key = kind + '-' + mode
        path = directory / key
        path.mkdir(exist_ok=True)
        if not (path / 'passed.json').exists():
            cards = idle_cards()
            if kind in ('timing', 'profile') and clock_card:
                cards = [c for c in cards if c['uuid'] == clock_card]
            if not cards:
                raise RuntimeError(f'No eligible idle device for {key}. No jobs queued. Resume {directory.parent}')
            chosen = cards if kind == 'quality' else cards[:1]
            current = {'fabric': matrix['fabric']} if kind == 'probe' else matrix
            attempt = path / new_id()
            attempt.mkdir()
            work = work_items(current, rows, len(chosen), kind)
            print(stage, key, [c['index'] for c in chosen], flush=True)
            with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
                futures = [pool.submit(launch, dict(kind=kind, mode=mode, card=c, work=w), attempt / str(c['index']))
                           for c, w in zip(chosen, work) if w]
                for future in futures:
                    future.result()
            validate_attempt(kind, mode, attempt, current, jobs)
            publish(path / 'passed.json', dict(attempt=attempt.name, files=hashes(attempt)))
        jobs[key] = load_jobs(path)
        if kind in ('timing', 'profile'):
            card = read(next(iter(jobs[key].values()))[0] / 'done.json')['card']['uuid']
            if clock_card and card != clock_card:
                raise RuntimeError('Timing device changed within stage')
            clock_card = card
    return jobs


def score(base, stage, config, rows, jobs, selection, destination):
    from .report import render
    matrices = config['stages']
    early = None
    if stage == 'P2b':
        early = matrices['P2a'], {'quality-vision': load_jobs(base / 'P2a/quality-vision')}
    destination.mkdir()
    report = summarize_stage(destination, matrices[stage], rows, jobs, early=early, selected=selection)
    render(destination, matrices, report)
    return report


def run(base, config, rows, record):
    previous = lock = None
    for stage in STAGES:
        protocol_sha, source_sha = digest(config), digest(source_state())
        if record['working_tree_hash'] != source_sha or record['config_hash'] != protocol_sha:
            raise RuntimeError('Implementation or config drift during campaign')
        verify_gate(stage, previous, lock, protocol_sha, source_sha)
        folder = base / stage
        folder.mkdir(exist_ok=True)
        done = folder / 'accepted.json'
        if not done.exists():
            if stage == 'P2b' and not (folder/'ap-probe.json').exists():
                sample = config['stages']['P2a']['fabric']
                groups = load_jobs(base/'P2a/quality-vision')['fabric']
                publish(folder/'ap-probe.json', probe_ap(sample, rows, groups, folder))
            jobs = dispatch(folder, stage, config['stages'][stage], rows)
            scores = folder / ('score-' + new_id())
            report = score(base, stage, config, rows, jobs, lock and lock['selected'], scores)
            result = dict(status='passed', stage=stage, protocol_sha=protocol_sha, source_sha=source_sha,
                          scores=scores.name, files=hashes(scores), ledgers={p.parent.name: sha(p)
                                  for p in folder.glob('*/passed.json')},
                          gpu_hours=sum(read(p)['gpu_hours'] for p in folder.glob('*/*/*/exit.json')))
            if stage == 'P2b':
                frozen = dict(selected=report['selection']['selected'], rule=report['selection'],
                              source_sha=source_sha, protocol_sha=protocol_sha, manifest=read(LOCK)['manifest_sha'],
                              development_sha=sha(scores / 'summary.json'))
                dump(scores / 'selection.lock.json', frozen)
                result.update(lock_sha=digest(frozen), files=hashes(scores), ap_probe_sha=sha(folder/'ap-probe.json'))
            if digest(source_state()) != source_sha:
                raise RuntimeError('Source changed during stage')
            publish(done, result)
        previous = accepted(folder, stage, record)
        scores = folder / previous['scores']
        if stage == 'P2b':
            lock = read(scores / 'selection.lock.json')
        print(stage, 'accepted', scores / 'REPORT.md', flush=True)
    if not (base / 'complete.json').exists():
        publish(base / 'complete.json', dict(**record, status='passed',
             gpu_hours=sum(read(base / s / 'accepted.json')['gpu_hours'] for s in STAGES),
             stages={s: sha(base / s / 'accepted.json') for s in STAGES}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('check')
    sub.add_parser('start')
    for action in ('resume', 'score'):
        cmd = sub.add_parser(action)
        cmd.add_argument('base', type=Path)
        if action == 'score':
            cmd.add_argument('stage', choices=STAGES)
    args = parser.parse_args()
    config, rows, freeze = verified()
    if args.action == 'check':
        for s, entries in config['stages'].items():
            print(s, len(entries), 'classes,', sum(len(e['queries']) for e in entries.values()), 'queries')
        return
    if args.action == 'start':
        if not idle_cards():
            raise RuntimeError('No idle GPU. No worker or monitor started.')
        base = HOME / 'campaigns' / new_id()
        record = snapshot(base, config, freeze, read(LOCK)['preflight_run'], 'inference')
        print('Campaign', base, flush=True)
    else:
        base = args.base.resolve(strict=True)
        record = read(base / 'run.json')
        if record['config_hash'] != digest(config) or base.name != record['run_id']:
            raise ValueError('Wrong parent or protocol')
    with (base / 'active.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'score':
            stage = args.stage
            if not (base / stage / 'accepted.json').exists():
                raise ValueError('Use resume for an unfinished stage')
            for earlier in STAGES:
                accepted(base / earlier, earlier, record)
                if earlier == stage:
                    break
            lock = None
            if stage == 'P3':
                prev = read(base / 'P2b/accepted.json')
                lock = read(base / 'P2b' / prev['scores'] / 'selection.lock.json')
                verify_gate('P3', prev, lock, digest(config), record['working_tree_hash'])
            child = HOME / 'score-only' / new_id()
            replay = snapshot(child, config, freeze, record['run_id'], 'score-only')
            jobs = {k+'-'+m: load_jobs(base / stage / (k+'-'+m)) for k, m in jobs_for(stage)}
            score(base, stage, config, rows, jobs, lock and lock['selected'], child / stage)
            dump(child / 'complete.json', dict(**replay, status='passed', gpu_hours=0, files=hashes(child / stage)))
            print(child)
        else:
            run(base, config, rows, record)


if __name__ == '__main__':
    main()
