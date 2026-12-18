"""P19 scientific inputs, source seal, phase gates and immutable shard assignments."""

import argparse
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import time
import unittest
import uuid

from extension.spatial_coverage.wc_fleet import DIR, ROOT, predecessor_release
import site_plan
from authority import allocate
from common6 import ALL, HERE, cohort, digest, encode, hashfile, keyset, load, publish, require, run_dir
from contract6 import items_for
from stages import immutable
from statistics6 import read_calibration


LOCK = ROOT / 'protocol.json'
PHASES = site_plan.PHASES
OMNI = site_plan.OMNI
IMAGES = 17_906
GRAM_FORMAT = 'f32le-triangle-xor-byte-shuffled-base64-v1'
OWN = ('PLAN.md', 'RUNNER.md', 'KERNEL.md', 'cover.py', 'cover.cpp', 'test_cover.py',
       'wc_routes.py', 'test_wc_routes.py', 'wc_fleet.py', 'wc_plan.py', 'wc_session.py',
       'wc_accept.py', 'wc_process.py', 'test_wc_runner.py')
SCIENCE = ('fleet6.py', 'extension/challengers/confirm.py',
           'extension/challengers/challenger_plan.py', 'extension/challengers/challenger_session.py',
           'extension/challengers/novel_routes.py', 'extension/challengers/facility.cpp',
           'extension/cross_routes.py', 'extension/stages.py')
identities = site_plan.identities
partitions = site_plan.partitions
reference_key = site_plan.reference_key
reverse_required = site_plan.reverse_required


def selector():
    from extension.spatial_coverage import wc_routes
    return wc_routes


def arms():
    labels = tuple(selector().ARMS)
    require(labels and len(labels) == len(set(labels))
            and all(isinstance(arm, str) and arm for arm in labels), 'P19 route inventory')
    return labels


def columns(phase):
    return arms() if phase == 'normal' else ALL + arms()


def tag(phase, ds):
    require((phase, ds) in PHASES, 'unknown P19 phase')
    return 'coverage-' + (phase if phase in ('smoke', 'dev') else f'{phase}-{ds}')


@lru_cache(maxsize=9)
def query_keys(phase, ds):
    return keyset([s for s, _ in identities(phase, ds)])


def signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=512)
def _file_hash(path, evidence):
    value = hashfile(path)
    require(signature(path) == evidence, f'changed while hashing {path}')
    return value


def file_hash(path):
    path = Path(path)
    return _file_hash(path, signature(path))


@lru_cache(maxsize=96)
def _read(path, evidence):
    record = load(path)
    require(signature(path) == evidence, f'changed while reading {path}')
    return record


def read(path):
    path = Path(path)
    return _read(path, signature(path))


def source_paths():
    return {name: HERE / name for name in (*SCIENCE, *(str((DIR / n).relative_to(HERE)) for n in OWN))}


def p5_binary():
    import cross_routes
    import novel_routes

    file = novel_routes.DIR / 'facility.cpp'
    return ROOT.parent / 'build' / ('facility-' + digest([file_hash(file), *cross_routes.FLAGS]) + '.so')


def binaries():
    return {'cover.so': ROOT / 'cover.so', 'p5-facility.so': p5_binary()}


def parent_files():
    from challenger_plan import SEAL, tag as p5_tag

    paths = {'p17_protocol': site_plan.LOCK, 'p5_protocol': SEAL}
    for phase, ds in PHASES:
        for study, tag_name in (('p17', site_plan.tag(phase, ds)), ('p5', p5_tag(phase, ds))):
            folder = run_dir(tag_name)
            for filename in ('accepted.json', 'index.json', 'scores.npy', 'jobs.json'):
                paths[f'{study}/{phase}/{ds}/{filename}'] = folder / filename
            if phase == 'cal':
                paths[f'{study}/{phase}/{ds}/cuts.json'] = folder / 'cuts.json'
    return paths


def inspect_parents():
    """Verify signed P17 and P5 evidence in place before writing a P19 seal."""
    import site_accept
    from challenger_plan import ARMS as P5_ARMS, SEAL as P5_LOCK
    from extension.challengers import confirm

    release = predecessor_release()
    require(release is not None, 'P17 must sign all nine phases and release its watcher and workers')
    p17 = site_plan.check()
    p5 = read(P5_LOCK)
    require(p5['stamp'] == digest(p5['spec']) and tuple(p5['spec']['arms']) == P5_ARMS
            and p5['spec']['parent'] == site_plan.original_stamp()
            and p5['spec']['extension_sources']['novel_routes.py']
            == file_hash(DIR.parent / 'challengers/novel_routes.py')
            and p5['spec']['extension_sources']['facility.cpp']
            == file_hash(DIR.parent / 'challengers/facility.cpp')
            and p5['spec']['binary'] == file_hash(p5_binary()), 'P5 plain selector changed')
    protected = set(ALL) | set(site_plan.ARMS) | set(P5_ARMS)
    require(protected.isdisjoint(arms()), 'P19 routes collide with archived output names')
    for phase, ds in PHASES:
        p17_rows, p17_values = site_accept.load_scores(phase, ds, p17)
        site_accept.load_index(phase, ds, p17)
        p5_rows, p5_values = confirm.scores(phase, ds, p5['stamp'])
        confirm.index(phase, ds, p5['stamp'])
        require(p17_rows == p5_rows == [s for s, _ in identities(phase, ds)]
                and len(p17_values) == len(p5_values), 'P5/P17 population mismatch')
    return dict(p17=p17, p5=p5['stamp'], release=release,
                files={name: file_hash(path) for name, path in parent_files().items()})


def definition():
    route = selector().inventory()
    require(isinstance(route, dict), 'P19 inventory must be a JSON object')
    return dict(selector=json.loads(encode(route)), phases=[list(pair) for pair in PHASES],
                images=IMAGES, arms=list(arms()), query_columns=list(columns('dev')),
                query_keys={tag(p, d): query_keys(p, d) for p, d in PHASES},
                gram=GRAM_FORMAT, p5='archived FL_plain order and reply on the matched 192-row input',
                readout='independent 192-row Qwen B1 SDPA BF16 / FP32 first-response log-softmax')


def filesystem():
    return dict(files={name: file_hash(path) for name, path in source_paths().items()},
                binaries={name: file_hash(path) for name, path in binaries().items()})


def seal():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not LOCK.exists(), 'unsealed CPU seal only')
    design = definition()
    inputs = inspect_parents()
    files = filesystem()
    static()
    suite = unittest.defaultTestLoader.discover(str(DIR), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun
            and files == filesystem() and design == definition() and inputs == inspect_parents(),
            'CPU tests failed or sources changed')
    spec = dict(design=design, parents=inputs, **files)
    stamp = digest(spec)
    snapshot = ROOT / 'sources' / stamp
    for name, path in {**source_paths(), **{f'binary/{n}': p for n, p in binaries().items()}}.items():
        dest = snapshot / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            partial = dest.with_name(f'.{dest.name}.{uuid.uuid4().hex}')
            try:
                with partial.open('xb') as output, path.open('rb') as source:
                    shutil.copyfileobj(source, output)
                    output.flush()
                    os.fsync(output.fileno())
                partial.chmod(0o400)
                require(file_hash(partial) == file_hash(path), 'P19 source copy mismatch')
                publish(partial, dest)
            finally:
                partial.unlink(missing_ok=True)
        require(file_hash(dest) == file_hash(path) and not dest.stat().st_mode & 0o222,
                'P19 source snapshot mismatch')
    immutable(LOCK, dict(spec=spec, stamp=stamp, tests=result.testsRun, sealed=time.time()))
    return check()


def check(full=True):
    record = read(LOCK)
    spec = record['spec']
    require(record['stamp'] == _protocol_stamp(signature(LOCK)) and not LOCK.stat().st_mode & 0o222
            and all(spec[k] == v for k, v in filesystem().items())
            and spec['design'] == definition(), 'P19 scientific definition changed')
    if full:
        parents = spec['parents']
        require(parents['release'] == predecessor_release() and parents['p17'] == site_plan.check()
                and parents['files'] == {n: file_hash(p) for n, p in parent_files().items()},
                'P19 parent evidence or release changed')
        folder = ROOT / 'sources' / record['stamp']
        paths = spec['files'] | {f'binary/{name}': sha for name, sha in spec['binaries'].items()}
        require(all(file_hash(folder / name) == sha and not (folder / name).stat().st_mode & 0o222
                    for name, sha in paths.items()), 'P19 snapshot changed')
    return record['stamp']


@lru_cache(maxsize=4)
def _protocol_stamp(evidence):
    return digest(_read(LOCK, evidence)['spec'])


def dependencies(phase, ds):
    from challenger_plan import tag as p5_tag

    tag(phase, ds)
    names = [site_plan.tag(phase, ds), p5_tag(phase, ds)]
    if phase != 'smoke':
        names.append(tag('smoke', 'KSDD2'))
    if phase in ('cal', 'test'):
        names.extend((tag('dev', 'KSDD2'), tag('normal', OMNI)))
    if phase == 'test':
        names.append(tag('cal', ds))
    return names


def gates(phase, ds, stamp):
    bound = {}
    names = dependencies(phase, ds)
    parent = read(LOCK)['spec']['parents']['files']
    for study, name in zip(('p17', 'p5'), names[:2], strict=True):
        folder = run_dir(name)
        for filename in ('accepted.json', 'index.json', 'scores.npy', 'jobs.json'):
            path = folder / filename
            sha = parent[f'{study}/{phase}/{ds}/{filename}']
            require(file_hash(path) == sha, 'changed signed parent phase artifact')
            bound[str(path)] = sha
    for name in names[2:]:
        folder = run_dir(name)
        path = folder / 'accepted.json'
        row = read(path)
        require(row['experiment'] == stamp and row['run'] == folder.name, 'unfinished P19 prerequisite')
        for field, filename in (('jobs_sha256', 'jobs.json'), ('index_sha256', 'index.json'),
                                ('scores_sha256', 'scores.npy')):
            evidence = folder / filename
            require(row[field] == file_hash(evidence), 'changed P19 prerequisite artifact')
            bound[str(evidence)] = row[field]
        bound[str(path)] = file_hash(path)
    if phase == 'test':
        folder = run_dir(tag('cal', ds))
        row = read(folder / 'accepted.json')
        path = folder / 'cuts.json'
        cuts = read_calibration(path)
        require(row['phase'] == 'cal' and row['dataset'] == ds and tuple(row['arms']) == columns('cal')
                and row['thresholds'] == len(cohort(ds, 'cal')[0]) * len(cuts.arm_ids) == len(cuts.rows)
                and cuts.arm_ids == columns('cal') and cuts.dataset == ds
                and cuts.digest == row['calibration_sha256']
                and file_hash(path) == row['cuts_sha256'] and not path.stat().st_mode & 0o222,
                'test requires independently signed P19 calibration')
        bound[str(path)] = row['cuts_sha256']
    return bound


def tasks(phase, ds, stamp, folder, bound):
    priority = PHASES.index((phase, ds))
    name = tag(phase, ds)
    config = file_hash(folder / 'config.json')
    protocol = file_hash(LOCK)
    banks = read(site_plan.LOCK)['spec']['parents']['banks']
    return {
        f'{priority:02}-{name}-{i:04}.json': dict(
            dataset=source, category=cat, phase=phase, cohort=ds, start=first, stop=stop,
            mode='bank' if phase == 'normal' else 'quality', keyset=keys,
            reference=banks[f'{source}/{cat}'], run=folder.name, folder=str(folder), config=config,
            protocol=protocol, experiment=stamp, gates=bound,
        )
        for i, (source, cat, first, stop, keys) in enumerate(partitions(phase, ds))
    }


def submit(phase, ds):
    stamp = check()
    names = dependencies(phase, ds)
    bound = gates(phase, ds, stamp)
    folder = allocate(tag(phase, ds), [run_dir(name).name for name in names],
                      experiment=stamp, phase=phase, dataset=ds, gates=bound, protocol=file_hash(LOCK))
    jobs = tasks(phase, ds, stamp, folder, bound)
    immutable(folder / 'jobs.json', jobs)
    return jobs


def check_job(job, key, stamp):
    phase, ds = job['phase'], job['cohort']
    folder = run_dir(tag(phase, ds))
    scope = read(folder / 'config.json')['scope']
    banks = read(site_plan.LOCK)['spec']['parents']['banks']
    require(job == read(folder / 'jobs.json')[key] and job['experiment'] == stamp == scope['experiment']
            and job['run'] == folder.name and job['folder'] == str(folder)
            and job['config'] == file_hash(folder / 'config.json') and job['protocol'] == file_hash(LOCK)
            == scope['protocol'] and scope['phase'] == phase and scope['dataset'] == ds
            and job['gates'] == scope['gates'] and all(file_hash(p) == h for p, h in job['gates'].items())
            and job['reference'] == banks[f"{job['dataset']}/{job['category']}"],
            'unregistered P19 shard or changed gate')
    return items_for(dict(job, phase='bank') if phase == 'normal' else job)


def static():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    seen = set()
    counts = {}
    for phase, ds in PHASES:
        rows = identities(phase, ds)
        ids = {reference_key(sample, held) for sample, held in rows}
        remaining = {sample['id'] for sample, _ in rows}
        groups = partitions(phase, ds)
        covered = []
        for source, cat, first, stop, keys in groups:
            normal = phase == 'normal'
            members = items_for(dict(dataset=source, category=cat, phase='bank' if normal else phase,
                                     mode='bank' if normal else 'quality', start=first, stop=stop, keyset=keys))
            covered.extend(sample['id'] for sample in members)
        total = len(covered)
        require(len(ids) == len(remaining) == len(rows), 'duplicate P19 identity in phase')
        if phase == 'dev':
            remaining -= {sample['id'] for sample, _ in identities('smoke', ds)}
        require(len(remaining) == total and remaining == set(covered) and seen.isdisjoint(remaining),
                'P19 stages overlap or have incomplete partitions')
        seen.update(remaining)
        counts[tag(phase, ds)] = (len(groups), total)
    require(len(seen) == IMAGES and counts[tag('normal', OMNI)][1] == 876,
            'incomplete P19 population')
    print('P19 partitions (shards, new images)', counts, len(seen), flush=True)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('static', 'seal', 'check'))
    action = parser.parse_args().action
    if action == 'static':
        static()
    elif action == 'seal':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only P19 seal')
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'seal.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print('P19 protocol', seal(), flush=True)
    else:
        print('P19 protocol', check(), flush=True)
