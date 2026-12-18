"""P17 scientific seal, immutable partitions and phase gates."""

import argparse
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

from site_fleet import DIR, P16, P16_LOCK, ROOT, predecessor_release
from site_routes import ARMS, inventory

for name in ('adaptive', 'challengers', 'severity'):
    path = str(DIR.parent / name)
    if path not in sys.path:
        sys.path.insert(0, path)

from authority import allocate
from common6 import ALL, DS, HERE, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import LOCK as BASE_LOCK, bank_source, items_for, worklist
from stages import immutable, ready
from statistics6 import read_calibration


LOCK = ROOT / 'protocol.json'
NORMAL = 'adaptive-normal-responses'
P5 = 'challenge-normal-all'
P11 = 'matched-utilities'
OMNI = 'all'
PHASES = (('smoke', 'KSDD2'), ('dev', 'KSDD2'), ('normal', OMNI),
          *((p, ds) for p in ('cal', 'test') for ds in DS))
SCORED = ALL + ARMS
CHUNK = {'smoke': 2, 'dev': 32, 'normal': 16, 'cal': 48, 'test': 32}
OWN = ('PLAN.md', 'SELECTORS.md', 'site_routes.py', 'site_fleet.py', 'site_plan.py', 'site_session.py',
       'site_process.py', 'site_accept.py', 'test_site_routes.py', 'test_site_pipeline.py')
SCIENCE = ('common6.py', 'contract6.py', 'worker6.py', 'features6.py', 'routes.py', 'routes.cpp',
           'history6.py', 'stage6.py', 'statistics6.py', 'matrix.csv', 'industrial.csv',
           'verification/archived.py', 'extension/adaptive/cache_maps.py',
           'extension/adaptive/normal_support.py', 'extension/adaptive/bank_response.py',
           'extension/adaptive/response_plan.py', 'extension/severity/risk.py',
           'extension/matched/utilities.py', 'extension/challengers/nested_reference.py',
           'extension/challengers/novel_routes.py')


def tag(phase, ds):
    require((phase, ds) in PHASES, 'unknown SITE phase')
    return 'site-' + (phase if phase in ('smoke', 'dev') else f'{phase}-{ds}')


def original(phase, ds):
    return phase if phase in ('smoke', 'dev') else f'{phase}-{ds}'


def reference_key(s, held=None):
    return s['id'] if held is None else f"{s['source']}/{s['category']}/{held}"


@lru_cache(maxsize=1)
def products():
    groups = {(ds, cat): refs for ds in DS for cat, refs in sorted(cohort(ds, 'cal')[0].items())}
    rows = [s for refs in groups.values() for s in refs]
    require(len(groups) == 28 and len(rows) == 876
            and all(len({s[k] for s in rows}) == len(rows)
                    for k in ('id', 'group_id', 'sha256', 'pixel_sha')), 'normal cohort identity')
    for product, refs in groups.items():
        require(len(refs) == (12 if product == ('MVTec', 'toothbrush') else 32)
                and all((s['source'], s['category']) == product and s['split'] == 'dev'
                        and s['official'] == 'train' and not s['gold'] for s in refs), 'normal provenance')
    return groups


def identities(phase, ds):
    require((phase, ds) in PHASES, 'unknown SITE phase')
    if phase == 'normal':
        return [(s, held) for refs in products().values() for held, s in enumerate(refs)]
    return [(s, None) for s in cohort(ds, phase)[1]]


@lru_cache(maxsize=9)
def partitions(phase, ds):
    require((phase, ds) in PHASES, 'unknown SITE phase')
    normal = phase == 'normal'
    groups = products() if normal else {(ds, cat): rows for cat, rows in sorted(
        worklist(ds, phase, 'quality').items())}
    answer = []
    for (source, cat), rows in groups.items():
        chunks = 24 if phase == 'dev' else math.ceil(len(rows) / CHUNK[phase])
        for i in range(chunks):
            first, stop = len(rows) * i // chunks, len(rows) * (i + 1) // chunks
            require(0 < stop - first <= CHUNK[phase], 'bad SITE shard size')
            answer.append((source, cat, first, stop, keyset(rows[first:stop])))
    return tuple(answer)


def reverse_required(sample, phase, held):
    if held is not None:
        return held == 0
    if phase == 'smoke':
        pilot = cohort('KSDD2', 'smoke')[1]
        return sample['id'] in (pilot[0]['id'], pilot[8]['id'])
    return False


def source_hashes():
    names = (*SCIENCE, *(f'extension/site_intervention/{name}' for name in OWN))
    return {name: hashfile(HERE / name) for name in names}


def receipt_hashes():
    from cache_maps import path_for
    from nested_reference import paths
    from normal_support import AR

    tags = ('banks', 'synthesis', 'history', 'inputs', 'expert-smoke', NORMAL, P5, P11, P16,
            *(original(p, ds) for p, ds in PHASES if p != 'normal'))
    receipts = {t: hashfile(run_dir(t) / 'accepted.json') for t in tags}
    maps = {f'{phase}/{ds}': hashfile(path_for(ds, phase) / 'receipt.json')
            for phase, ds in PHASES if phase not in ('smoke', 'normal')}
    normal = {}
    for ds, cat in products():
        normal[f'{ds}/{cat}'] = dict(loo=hashfile(AR / 'library' / f'{ds}-{cat}' / 'accepted.json'),
                                     nested=hashfile(paths(ds, cat)[1]))
    return dict(accepted=receipts, query_maps=maps, normal=normal,
                original_protocol=hashfile(BASE_LOCK))


def original_stamp():
    seal = load(BASE_LOCK)
    require(seal['stamp'] == digest(seal['spec']) and tuple(seal['spec']['arm_ids']) == ALL,
            'invalid E006 base seal')
    require(all(hashfile(run_dir(tag) / 'accepted.json') == sha
                for tag, sha in seal['spec']['history'].items()), 'original E006 input receipt changed')
    return seal['stamp']


def inspect_parents():
    """Read and bind accepted input metadata without running an inference path."""
    from cache_maps import MAPS, ORDERS, path_for
    from nested_reference import paths
    from normal_support import AR, MAP_ORDER

    release = predecessor_release()
    require(release is not None, 'P16 must sign all work and release its workers')
    base = original_stamp()
    receipts = receipt_hashes()
    p1 = run_dir(NORMAL)
    p5 = run_dir(P5)
    p16 = run_dir(P16)
    one, five, sixteen = (load(path / 'accepted.json') for path in (p1, p5, p16))
    p16_inputs = load(P16_LOCK)['spec']['inputs']
    require(p16_inputs['original'] == base
            and all(p16_inputs['accepted'][t] == receipts['accepted'][t] for t in ('banks', NORMAL, P5))
            and p16_inputs['p1'] == one['stamp'] and p16_inputs['p5'] == five['experiment'],
            'P16 original acceptance or normal parent changed')
    ids = {reference_key(s, held) for s, held in identities('normal', OMNI)}
    for path, rec in ((p1, one), (p5, five), (p16, sixteen)):
        require(rec['run'] == path.name and rec.get('images', rec.get('images_new')) == 876
                and hashfile(path / 'index.json') == rec['index_sha256']
                and set(load(path / 'index.json')) == ids, 'signed normal parent index')
    require(one['phase'] == 'normal_loo' and one['repeats'] == 28 * len(one['arms'])
            and five['phase'] == 'normal' and five['extra_forwards'] == 28 * len(five['arms'])
            and 'AP192' in one['arms'], 'wrong normal parent protocol')
    banks = {}
    for (ds, cat), refs in products().items():
        key = f'{ds}/{cat}'
        folder, signature = bank_source(ds, cat, base)
        rec = load(folder / 'bank.json')
        index = one['products'][key]
        loo = AR / 'library' / f'{ds}-{cat}' / 'accepted.json'
        normal = load(loo)
        scale_path, scale_mark = paths(ds, cat)
        scales = load(scale_mark)
        require(keyset(refs) == rec['keyset'] == index['keys'] == normal['order'] == scales['order']
                and rec['sha256'] == index['library'] == normal['bank'] == scales['bank']
                and rec['protocol'] == normal['parent'] == scales['parent'] == base
                and scales['reference'] == hashfile(loo) and scales['sha256'] == hashfile(scale_path)
                and normal['sha256'] == hashfile(loo.parent / 'normal.npy')
                and normal['maps'] == list(MAP_ORDER) and normal['references'] == scales['n'] == len(refs)
                and all((v['id'], v['group_id'], v['image']) == (s['id'], s['group_id'], s['sha256'])
                        for v, s in zip(rec['order'], refs, strict=True)), 'normal library mismatch')
        banks[key] = dict(metadata=signature, bank=rec['sha256'], keys=rec['keyset'])
        require(banks[key] == p16_inputs['banks'][key], 'P16 elected bank changed')
    utilities = run_dir(P11)
    u = load(utilities / 'accepted.json')
    require(u['design']['criteria'][53] == dict(utility='U53', anomaly='top', beta=0., weight=6),
            'wrong P11 U53 endpoint')
    for phase, ds in PHASES:
        if phase in ('smoke', 'normal'):
            continue
        name = original(phase, ds)
        destination = path_for(ds, phase)
        cache = load(destination / 'receipt.json')
        parent = load(run_dir(name) / 'accepted.json')
        keys = keyset(cohort(ds, phase)[1])
        require(destination.name == name and parent['stamp'] == base and parent['order'] == keys
                and cache['keys'] == keys == u['keys'][name + '.npy']
                and cache['parent'] == u['design']['raw'][name] == receipts['accepted'][name]
                and list(MAPS) == cache['maps'] and list(ORDERS) == cache['orders']
                and cache['sources'] == hashfile(DIR.parent / 'adaptive/cache_maps.py')
                and all(cache[column + '_sha256'] == hashfile(destination / (column + '.npy'))
                        for column in ('input', 'order'))
                and hashfile(utilities / (name + '.npy')) == u['outputs'][name + '.npy'],
                'signed query geometry mismatch')
    return dict(base=base, receipts=receipts, p16_release=release, banks=banks)


def definition():
    return dict(selector=inventory(), phases=[list(pair) for pair in PHASES], columns=list(SCORED),
                query_keys={tag(p, d): keyset([s for s, _ in identities(p, d)]) for p, d in PHASES},
                chunk=CHUNK, new_reads='all 56 arms independently per image',
                readout='original 192-row Qwen B1 SDPA BF16 / FP32 first-response log-softmax')


def seal():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not LOCK.exists(), 'unsealed CPU seal only')
    spec = dict(parents=inspect_parents(), files=source_hashes(), design=definition())
    suite = unittest.defaultTestLoader.discover(str(DIR), pattern='test_site_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from test_site_pipeline import verify_development_geometry
    verify_development_geometry()
    require(result.wasSuccessful() and not result.skipped and result.testsRun >= 16
            and spec == dict(parents=inspect_parents(), files=source_hashes(), design=definition()),
            'CPU tests failed or source changed')
    stamp = digest(spec)
    snapshot = ROOT / 'sources' / stamp
    for name, sha in spec['files'].items():
        path = snapshot / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            shutil.copyfile(HERE / name, path)
            path.chmod(0o400)
        require(hashfile(path) == sha, 'different source snapshot')
    put(LOCK, dict(spec=spec, stamp=stamp, tests=result.testsRun, sealed=time.time()), pretty=True)
    return check()


def check(full=True):
    record = load(LOCK)
    spec = record['spec']
    require(record['stamp'] == digest(spec) and spec['files'] == source_hashes()
            and spec['design'] == definition(), 'SITE definition changed')
    if full:
        require(spec['parents']['receipts'] == receipt_hashes()
                and spec['parents']['p16_release'] == predecessor_release()
                and all(hashfile(ROOT / 'sources' / record['stamp'] / name) == sha
                        for name, sha in spec['files'].items()), 'SITE parents or snapshot changed')
    return record['stamp']


def dependencies(phase, ds):
    require((phase, ds) in PHASES, 'unknown SITE phase')
    prior = ['banks', 'synthesis', P16, NORMAL, P5, P11]
    if phase != 'normal':
        prior.append(original(phase, ds))
    if phase != 'smoke':
        prior.append(tag('smoke', 'KSDD2'))
    if phase in ('cal', 'test'):
        prior.extend((tag('dev', 'KSDD2'), tag('normal', OMNI)))
    if phase == 'test':
        prior.append(tag('cal', ds))
    return prior


def gates(phase, ds, stamp):
    names = dependencies(phase, ds)
    paths = {t: run_dir(t) / 'accepted.json' for t in names}
    for t, path in paths.items():
        if t.startswith('site-'):
            r = load(path)
            require(r['experiment'] == stamp and r['run'] == path.parent.name
                    and r['jobs_sha256'] == hashfile(path.parent / 'jobs.json')
                    and r['index_sha256'] == hashfile(path.parent / 'index.json')
                    and r['scores_sha256'] == hashfile(path.parent / 'scores.npy'), 'unsigned SITE prerequisite')
    resolved = {str(path): hashfile(path) for path in paths.values()}
    if phase == 'test':
        now = run_dir(tag('cal', ds))
        rec = load(now / 'accepted.json')
        file = now / 'cuts.json'
        cuts = read_calibration(file)
        require(rec['phase'] == 'cal' and rec['dataset'] == ds and tuple(rec['arms']) == SCORED
                and rec['thresholds'] == len(cohort(ds, 'cal')[0]) * len(SCORED) == len(cuts.rows)
                and cuts.arm_ids == SCORED and cuts.dataset == ds and cuts.digest == rec['calibration_sha256']
                and hashfile(file) == rec['cuts_sha256'] and not file.stat().st_mode & 0o222,
                'test requires independently sealed 120-column calibration')
        resolved[str(file)] = rec['cuts_sha256']
    return resolved


def tasks(phase, ds, stamp, folder, bound):
    priority = PHASES.index((phase, ds))
    name = tag(phase, ds)
    config = hashfile(folder / 'config.json')
    protocol = hashfile(LOCK)
    locked = load(LOCK)['spec']['parents']['banks']
    return {f'{priority:02}-{name}-{j:04}.json': dict(
                dataset=source, category=cat, phase=phase, start=first, stop=stop,
                mode='bank' if phase == 'normal' else 'quality', keyset=keys,
                reference=locked[f'{source}/{cat}'], run=folder.name, folder=str(folder), config=config,
                protocol=protocol, experiment=stamp, gates=bound)
            for j, (source, cat, first, stop, keys) in enumerate(partitions(phase, ds))}


def submit(phase, ds):
    stamp = check()
    parents = dependencies(phase, ds)
    require(all(ready(t) for t in parents), 'missing signed SITE prerequisite')
    bound = gates(phase, ds, stamp)
    folder = allocate(tag(phase, ds), [run_dir(p).name for p in parents], experiment=stamp,
                      phase=phase, dataset=ds, gates=bound, protocol=hashfile(LOCK))
    jobs = tasks(phase, ds, stamp, folder, bound)
    immutable(folder / 'jobs.json', jobs)
    return jobs


def check_job(job, key, stamp):
    phase = job['phase']
    ds = OMNI if phase == 'normal' else job['dataset']
    folder = run_dir(tag(phase, ds))
    scope = load(folder / 'config.json')['scope']
    require(job == load(folder / 'jobs.json')[key] and job['experiment'] == stamp == scope['experiment']
            and job['run'] == folder.name and job['folder'] == str(folder)
            and job['config'] == hashfile(folder / 'config.json') and scope['phase'] == phase
            and scope['dataset'] == ds and job['protocol'] == scope['protocol'] == hashfile(LOCK)
            and job['gates'] == scope['gates'] and all(hashfile(p) == h for p, h in job['gates'].items())
            and job['reference'] == load(LOCK)['spec']['parents']['banks'][f"{job['dataset']}/{job['category']}"],
            'unregistered SITE shard or changed gate')
    return items_for(dict(job, phase='bank') if phase == 'normal' else job)


def static():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    result = {tag(p, d): (len(partitions(p, d)), sum(stop - start for _, _, start, stop, _ in partitions(p, d)))
              for p, d in PHASES}
    require(result['site-smoke'][1] == 16 and result['site-dev'][1] == 615
            and result['site-normal-all'][1] == 876 and len(SCORED) == len(set(SCORED)) == 120,
            'SITE population or inventory')
    print('SITE partitions (shards, new images)', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('static', 'seal', 'check'))
    action = parser.parse_args().action
    if action == 'static':
        static()
    else:
        print('SITE protocol', (seal if action == 'seal' else check)(), flush=True)
