"""P25 scientific inputs, source seal, phase gates and immutable shard assignments."""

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

from extension.residual_scale.rs_fleet import DIR, ROOT, predecessor_release
from extension.spatial_coverage import wc_plan
from authority import AUTH, SOURCE, allocate
import en_plan
import freeze as f155
import site_plan
import stages as f155_rows
import stage6 as original_rows
from common6 import ALL, HERE, cohort, digest, encode, hashfile, keyset, load, publish, require, run_dir
from contract6 import LOCK as BASE_LOCK, bank_source, items_for
from stages import immutable
from statistics6 import read_calibration


LOCK = ROOT / 'protocol.json'
PHASES = site_plan.PHASES
OMNI = site_plan.OMNI
IMAGES = 17_906
OWN = ('PLAN.md', 'RUNNER.md', 'SELECTORS.md', 'rs_routes.py', 'test_rs_routes.py',
       'rs_fleet.py', 'rs_plan.py', 'rs_session.py', 'rs_accept.py', 'rs_process.py',
       'test_rs_runner.py')
OPERATIONS = ('rs_context.py', 'rs_control.py', 'lane6.py', '../authority.py',
              '../operations/control.py', '../operations/context.py', '../operations/lane6.py')
SCIENCE = ('common6.py', 'contract6.py', 'features6.py', 'fleet6.py', 'history6.py',
           'routes.py', 'routes.cpp', 'stage6.py', 'statistics6.py', 'worker6.py',
           'verification/archived.py', 'extension/design.py', 'extension/freeze.py',
           'extension/grid.csv', 'extension/current.json', 'extension/cross_routes.py', 'extension/cross_routes.cpp',
           'extension/stages.py', 'extension/dispatch.py', 'extension/wide/wide_fleet.py',
           'extension/expanded_normal/en_audit.py', 'extension/expanded_normal/en_d1.py',
           'extension/expanded_normal/en_fleet.py', 'extension/expanded_normal/en_plan.py',
           'extension/expanded_normal/en_session.py', 'extension/adaptive/bank_response.py',
           'extension/adaptive/response_audit.py', 'extension/site_intervention/site_plan.py',
           'extension/site_intervention/site_session.py', 'extension/spatial_coverage/wc_plan.py',
           'extension/spatial_coverage/wc_fleet.py')
identities = site_plan.identities
partitions = site_plan.partitions
reference_key = site_plan.reference_key
reverse_required = site_plan.reverse_required
file_hash = wc_plan.file_hash
read = wc_plan.read
signature = wc_plan.signature


def selector():
    from extension.residual_scale import rs_routes
    return rs_routes


def arms():
    labels = tuple(selector().ARMS)
    require(labels == tuple(f'RS{i:03d}' for i in range(71)), 'P25 route inventory')
    return labels


def anchors():
    from design import CELLS

    labels = tuple(selector().ANCHORS)
    expected = {name for (d, a, lam, _, _), name in CELLS.items()
                if (d, a) == ('res', 'base') and lam in (2, 4, 8)}
    require(len(labels) == len(expected) == 15 and set(labels) == expected, 'P25 witness inventory')
    return labels


def columns(phase):
    return arms() if phase == 'normal' else ALL + arms()


def tag(phase, ds):
    require((phase, ds) in PHASES, 'unknown P25 phase')
    return 'residual-scale-' + (phase if phase in ('smoke', 'dev') else f'{phase}-{ds}')


@lru_cache(maxsize=9)
def query_keys(phase, ds):
    return keyset([s for s, _ in identities(phase, ds)])


def source_paths():
    paths = {name: HERE / name for name in SCIENCE}
    for name in OWN + OPERATIONS:
        path = (DIR / name).resolve()
        paths[str(path.relative_to(HERE))] = path
    return paths


def operational_sources():
    files = read(LOCK)['spec']['files']
    return {name: files[str((DIR / name).resolve().relative_to(HERE))] for name in OPERATIONS}


def binaries():
    from extension import cross_routes

    return {'cross_routes.so': cross_routes.prepare_kernel()}


def upstream(phase, ds):
    if phase == 'normal':
        return {'p16': en_plan.tag('full'), 'p16-pilot': en_plan.tag('pilot'),
                'p1': site_plan.NORMAL, 'p5': site_plan.P5}
    return {'e006': site_plan.original(phase, ds), 'f155': f155.tag(phase, ds)}


def phase_files(phase, ds):
    paths = {}
    for study, name in upstream(phase, ds).items():
        folder = run_dir(name)
        filenames = ('accepted.json', 'index.json', 'jobs.json')
        if study != 'p1':
            filenames += ('scores.npy',)
        if phase == 'cal':
            filenames += ('cuts.json',)
        paths.update({f'{study}/{phase}/{ds}/{filename}': folder / filename for filename in filenames})
    if phase == 'cal':
        paths[f'p19/{phase}/{ds}/cuts.json'] = run_dir(wc_plan.tag(phase, ds)) / 'cuts.json'
    return paths


def parent_files():
    from response_audit import response_path

    paths = {'e006_protocol': BASE_LOCK, 'f155_protocol': f155.LOCK, 'p16_protocol': en_plan.LOCK,
             'p1_protocol': en_plan.p1.LOCK, 'e006_archive': HERE / 'results/execution.json'}
    base = site_plan.original_stamp()
    for ds, cat in site_plan.products():
        paths[f'bank/{ds}/{cat}'] = bank_source(ds, cat, base)[0] / 'bank.json'
        paths[f'p1/{ds}/{cat}/scores'] = response_path(ds, cat)
    for phase, ds in PHASES:
        paths.update(phase_files(phase, ds))
    return paths


def inspect_parents():
    """Verify the predecessor and signed readouts before a P25 seal is written."""
    from en_audit import read_join
    from response_audit import responses
    from verification.archived import install
    from design import ADDED, COMBINED

    release = predecessor_release()
    require(release is not None, 'P19 must sign all nine phases and release its watcher and workers')
    p19 = wc_plan.check()
    base = install()
    factorial = f155.check()
    require(site_plan.original_stamp() == base and
            read(f155.LOCK)['spec']['kernel'] == file_hash(binaries()['cross_routes.so']),
            'P25 E006 or crossed selector changed')
    normal, normal_index, normal_scores = read_join('full')
    pilot, pilot_index, _ = read_join('pilot')
    p16 = en_plan.check()
    normal_inputs = read(en_plan.LOCK)['spec']['inputs']
    require(normal['experiment'] == pilot['experiment'] == p16
            and normal_inputs['original'] == base and normal_inputs['factorial'] == factorial
            and set(anchors()) <= set(en_plan.ARMS) & set(COMBINED)
            and set(arms()).isdisjoint(set(COMBINED) | set(en_plan.ARMS))
            and len(normal_index) == len(normal_scores) == 876 and len(pilot_index) == 2
            and all(normal_index[key] == value for key, value in pilot_index.items()),
            'P25 normal signed population or endpoint inventory')
    for ds, cat in site_plan.products():
        responses(ds, cat)
    for phase, ds in PHASES:
        if phase == 'normal':
            continue
        e006 = site_plan.original(phase, ds)
        originals, original = original_rows.load_scores(e006, base)
        queries, scores = f155_rows.load_scores(phase, ds, factorial)
        old_index = original_rows.read_index(e006, base)
        f155_index = f155_rows.read_index(phase, ds, factorial)
        keys = {sample['id'] for sample in queries}
        require(originals == queries == [s for s, _ in identities(phase, ds)]
                and set(old_index) == set(f155_index) == keys
                and (scores[:, :len(ALL)] == original).all()
                and scores.shape[1] == len(ALL) + len(ADDED), 'P25 E006 or F155 signed query coverage')
    return dict(base=base, f155=factorial, p16=p16, p19=p19, release=release,
                files={name: file_hash(path) for name, path in parent_files().items()})


def definition():
    route = selector().inventory()
    require(isinstance(route, dict), 'P25 inventory must be a JSON object')
    return dict(selector=json.loads(encode(route)), phases=[list(pair) for pair in PHASES],
                images=IMAGES, arms=list(arms()), anchors=list(anchors()), query_columns=list(columns('dev')),
                query_keys={tag(p, d): query_keys(p, d) for p, d in PHASES},
                geometry=selector().EVIDENCE_SCHEMA, authorization=AUTH,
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
    suite = unittest.defaultTestLoader.loadTestsFromNames(['test_rs_routes', 'test_rs_runner'])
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
                require(file_hash(partial) == file_hash(path), 'P25 source copy mismatch')
                publish(partial, dest)
            finally:
                partial.unlink(missing_ok=True)
        require(file_hash(dest) == file_hash(path) and not dest.stat().st_mode & 0o222,
                'P25 source snapshot mismatch')
    immutable(LOCK, dict(spec=spec, stamp=stamp, tests=result.testsRun, sealed=time.time()))
    return check()


def check(full=True):
    record = read(LOCK)
    spec = record['spec']
    require(record['stamp'] == _protocol_stamp(signature(LOCK)) and not LOCK.stat().st_mode & 0o222
            and all(spec[k] == v for k, v in filesystem().items())
            and spec['design'] == definition() and hashfile(SOURCE) == AUTH,
            'P25 scientific definition or current authority changed')
    if full:
        parents = spec['parents']
        require(parents['release'] == predecessor_release()
                and parents['files'] == {n: file_hash(p) for n, p in parent_files().items()},
                'P25 parent evidence or release changed')
        folder = ROOT / 'sources' / record['stamp']
        paths = spec['files'] | {f'binary/{name}': sha for name, sha in spec['binaries'].items()}
        require(all(file_hash(folder / name) == sha and not (folder / name).stat().st_mode & 0o222
                    for name, sha in paths.items()), 'P25 snapshot changed')
    return record['stamp']


@lru_cache(maxsize=4)
def _protocol_stamp(evidence):
    return digest(wc_plan._read(LOCK, evidence)['spec'])


def dependencies(phase, ds):
    tag(phase, ds)
    names = list(upstream(phase, ds).values())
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
    for name, path in phase_files(phase, ds).items():
        sha = parent[name]
        require(file_hash(path) == sha, 'changed signed parent phase artifact')
        bound[str(path)] = sha
    for name in names[len(upstream(phase, ds)):]:
        folder = run_dir(name)
        path = folder / 'accepted.json'
        row = read(path)
        p, d = row['phase'], row['dataset']
        require(row['experiment'] == stamp and row['run'] == folder.name and tag(p, d) == name
                and row['protocol'] == file_hash(LOCK) and row['order'] == query_keys(p, d)
                and tuple(row['arms']) == columns(p) and row['images'] == len(identities(p, d))
                and not path.stat().st_mode & 0o222, 'unfinished P25 prerequisite')
        for field, filename in (('jobs_sha256', 'jobs.json'), ('index_sha256', 'index.json'),
                                ('scores_sha256', 'scores.npy')):
            evidence = folder / filename
            require(row[field] == file_hash(evidence) and not evidence.stat().st_mode & 0o222,
                    'changed P25 prerequisite artifact')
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
                'test requires independently signed P25 calibration')
        bound[str(path)] = row['cuts_sha256']
    return bound


def tasks(phase, ds, stamp, folder, bound):
    priority = PHASES.index((phase, ds))
    name = tag(phase, ds)
    config = file_hash(folder / 'config.json')
    protocol = file_hash(LOCK)
    banks = read(en_plan.LOCK)['spec']['inputs']['banks']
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
    config = read(folder / 'config.json')
    scope = config['scope']
    banks = read(en_plan.LOCK)['spec']['inputs']['banks']
    require(config['authorization'] == AUTH and job == read(folder / 'jobs.json')[key]
            and job['experiment'] == stamp == scope['experiment']
            and job['run'] == folder.name and job['folder'] == str(folder)
            and job['config'] == file_hash(folder / 'config.json') and job['protocol'] == file_hash(LOCK)
            == scope['protocol'] and scope['phase'] == phase and scope['dataset'] == ds
            and job['gates'] == scope['gates'] and all(file_hash(p) == h for p, h in job['gates'].items())
            and job['reference'] == banks[f"{job['dataset']}/{job['category']}"],
            'unregistered P25 shard or changed gate')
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
        require(len(ids) == len(remaining) == len(rows), 'duplicate P25 identity in phase')
        if phase == 'dev':
            remaining -= {sample['id'] for sample, _ in identities('smoke', ds)}
        require(len(remaining) == total and remaining == set(covered) and seen.isdisjoint(remaining),
                'P25 stages overlap or have incomplete partitions')
        seen.update(remaining)
        counts[tag(phase, ds)] = (len(groups), total)
    require(len(seen) == IMAGES and counts[tag('normal', OMNI)][1] == 876,
            'incomplete P25 population')
    print('P25 partitions (shards, new images)', counts, len(seen), flush=True)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('static', 'seal', 'check'))
    action = parser.parse_args().action
    if action == 'static':
        static()
    elif action == 'seal':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only P25 seal')
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'seal.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print('P25 protocol', seal(), flush=True)
    else:
        print('P25 protocol', check(), flush=True)
