"""Register P16 only after the signed P10 run and its workers have drained."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
import unittest

DIR = Path(__file__).resolve().parent
for folder in (DIR.parent, *(DIR.parent / name for name in ('adaptive', 'challengers', 'wide'))):
    sys.path.insert(0, str(folder))

from authority import AUTH, SOURCE, allocate
from common6 import DS, HERE, R, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import bank_source
from en_fleet import ROOT, wide_drain
from en_routes import ENDPOINTS, FRESH, SHORT, missing, response_arms
from verification.archived import install
import challenger_plan as p5
import confirm as p5_confirmation
import freeze
import response_plan as p1
from stages import immutable
import wide_accept
import wide_plan as p10

TAG = 'expanded-normal'
P5 = p5.tag('normal', p5.OMNI)
LOCK = ROOT / 'protocol.json'
CHUNK = 2
PILOT = (*SHORT, 0, 2)
TAGS = ('banks', p1.TAG, P5, p10.tag('smoke'), p10.tag('dev'))
ARMS = (*ENDPOINTS, *p5.ARMS)
OWN = ('PLAN.md', 'en_fleet.py', 'en_plan.py', 'en_routes.py', 'en_session.py',
       'en_audit.py', 'en_process.py', 'en_d1.py', 'test_expanded_normal.py')
UPSTREAM = ('matrix.csv', 'features6.py', 'routes.py', 'routes.cpp', 'contract6.py',
            'worker6.py', 'fleet6.py', 'verification/archived.py', 'extension/grid.csv',
            'extension/authority.py', 'extension/design.py', 'extension/cross_routes.py',
            'extension/cross_routes.cpp', 'extension/extra_routes.py', 'extension/inference.py',
            'extension/stages.py', 'extension/dispatch.py', 'extension/adaptive/normal_support.py',
            'extension/adaptive/bank_response.py', 'extension/adaptive/response_audit.py',
            'extension/adaptive/response_plan.py', 'extension/challengers/challenger_session.py',
            'extension/challengers/confirm.py', 'extension/wide/wide_plan.py',
            'extension/wide/wide_accept.py', 'extension/wide/wide_fleet.py',
            'extension/operations/context.py', 'extension/operations/control.py',
            'extension/operations/lane6.py')

require(len(ARMS) == len(set(ARMS)) == 225 and len(p5.ARMS) == 12, 'unified arm inventory')


def tag(phase):
    require(phase in ('pilot', 'full'), 'normal pilot or full only')
    return TAG + '-' + phase


def source_hashes():
    return {str(path.relative_to(HERE)): hashfile(path)
            for path in [*(DIR / name for name in OWN), *(HERE / name for name in UPSTREAM)]}


@lru_cache(maxsize=1)
def groups():
    products = {(ds, cat): refs for ds in DS for cat, refs in sorted(cohort(ds, 'cal')[0].items())}
    refs = [s for items in products.values() for s in items]
    identify = ('id', 'group_id', 'sha256', 'pixel_sha', 'image_path')
    require(len(products) == 28 and len(refs) == 876
            and all(len({s[k] for s in refs}) == len(refs) for k in identify),
            'shared or missing normal source images')
    for product, items in products.items():
        require(len(items) == (12 if product == SHORT else 32)
                and all((s['source'], s['category']) == product and s['split'] == 'dev'
                        and s['official'] == 'train' and not s['gold'] for s in items),
                'ineligible library product')
    query = [s for ds in DS for phase in (('dev', 'cal', 'test') if ds == 'KSDD2' else ('cal', 'test'))
             for s in cohort(ds, phase)[1]]
    require(all({s[k] for s in refs}.isdisjoint(s[k] for s in query) for k in identify),
            'library overlaps the evaluation partitions')
    return products


def reference_key(sample, held):
    return f"{sample['source']}/{sample['category']}/{held}"


def identities(phase):
    if phase == 'pilot':
        return [(sample, i) for i, sample in enumerate(groups()[SHORT][:PILOT[3]])]
    require(phase == 'full', 'unknown normal stage')
    return [(s, i) for refs in groups().values() for i, s in enumerate(refs)]


def partitions(phase):
    if phase == 'pilot':
        yield PILOT
        return
    require(phase == 'full', 'unknown normal stage')
    for (ds, category), refs in groups().items():
        first = PILOT[3] if (ds, category) == SHORT else 0
        for start in range(first, len(refs), CHUNK):
            yield ds, category, start, min(len(refs), start + CHUNK)


def inspect_parents(base, *, include_wide):
    normal = run_dir(p1.TAG)
    challenge = run_dir(P5)
    one = load(normal / 'accepted.json')
    five = load(challenge / 'accepted.json')
    p1_stamp = p1.check(base)
    p5_stamp = p5.check()
    all_refs = identities('full')
    ids = {reference_key(s, i) for s, i in all_refs}
    require(one['stamp'] == p1_stamp and one['run'] == normal.name and tuple(one['arms']) == p1.ARMS
            and one['phase'] == 'normal_loo' and one['images'] == 876 and one['scored'] == 876 * len(p1.ARMS)
            and one['repeats'] == 28 * len(p1.ARMS)
            and hashfile(normal / 'index.json') == one['index_sha256']
            and set(load(normal / 'index.json')) == ids, 'P1 normal receipt')
    _, five_table = p5_confirmation.scores('normal', p5.OMNI, p5_stamp)
    require(set(p5_confirmation.index('normal', p5.OMNI, p5_stamp)) == ids
            and five['images_new'] == 876 and five['scored_new'] == five_table.size
            and five['extra_forwards'] == 28 * len(p5.ARMS), 'P5 normal receipt')
    banks = {}
    for (ds, category), refs in groups().items():
        key = f'{ds}/{category}'
        folder, metadata = bank_source(ds, category, base)
        bank = load(folder / 'bank.json')
        p1_product = one['products'][key]
        require(bank['keyset'] == keyset(refs) == p1_product['keys']
                and bank['sha256'] == p1_product['library']
                and all(r['id'] == s['id'] and r['group_id'] == s['group_id'] and r['image'] == s['sha256']
                        for r, s in zip(bank['order'], refs, strict=True)), 'normal bank/source identity')
        p1_array = normal / 'slices' / f'{ds}-{category}.npy'
        require(hashfile(p1_array) == p1_product['sha256'], 'P1 score array changed')
        tensor_shapes = {'merger': [len(refs) * 576, 3584],
                         **{f'layer{n}': [len(refs) * 2304, 1280] for n in (8, 16, 24, 32)}}
        require(all(bank['tensors'][k]['shape'] == shape for k, shape in tensor_shapes.items())
                and (len(refs) - 1) * 576 > 3584 and (len(refs) - 2) * 576 >= 1024,
                'A4 covariance or A5 internal LOO support')
        banks[key] = dict(metadata=metadata, bank=bank['sha256'], keys=bank['keyset'])
    result = dict(original=base, factorial=freeze.check(), p1=p1_stamp, p5=p5_stamp, banks=banks)
    if include_wide:
        drain = wide_drain()
        require(drain is not None, 'P10 must stop after signing every job, with no unresolved failures')
        wide = p10.check()
        for phase in ('smoke', 'dev'):
            wide_accept.bound(phase, wide)
        result.update(p10=wide, p10_drain=drain, accepted=parent_hashes())
    return result


def parent_hashes():
    return {name: hashfile(run_dir(name) / 'accepted.json') for name in TAGS}


def plan(base):
    return dict(inputs=inspect_parents(base, include_wide=True), files=source_hashes(),
                authorization=AUTH, rows=keyset([s for s, _ in identities('full')]),
                endpoints=list(ARMS), fresh=list(FRESH), p1=list(p1.ARMS), p5=list(p5.ARMS),
                pilot=list(PILOT), chunk=CHUNK, missing={'/'.join(SHORT): missing(*SHORT)},
                readout='Qwen original compressed 192-row B1 SDPA BF16; FP32 first-token log-softmax')


def seal():
    require(not LOCK.exists() and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'unsealed CPU check only')
    base = install()
    spec = plan(base)
    from en_audit import verify_reuse
    verify_reuse()
    tests = unittest.defaultTestLoader.loadTestsFromName('test_expanded_normal')
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    require(result.wasSuccessful() and result.testsRun >= 8 and not result.skipped
            and spec == plan(base), 'unverified P16 protocol')
    put(LOCK, dict(spec=spec, stamp=digest(spec), tests=result.testsRun, sealed=time.time()), pretty=True)
    return check()


def check():
    seal = load(LOCK)
    spec = seal['spec']
    require(seal['stamp'] == digest(spec) and spec['files'] == source_hashes()
            and spec['authorization'] == AUTH == hashfile(SOURCE)
            and spec['inputs']['accepted'] == parent_hashes()
            and spec['rows'] == keyset([s for s, _ in identities('full')])
            and spec['endpoints'] == list(ARMS) and spec['fresh'] == list(FRESH)
            and spec['p1'] == list(p1.ARMS) and spec['p5'] == list(p5.ARMS)
            and spec['missing'] == {'/'.join(SHORT): missing(*SHORT)}, 'P16 lock changed')
    return seal['stamp']


def gates(phase):
    parents = parent_hashes()
    if phase == 'full':
        folder = run_dir(tag('pilot'))
        pilot = load(folder / 'accepted.json')
        require(pilot['experiment'] == check() and pilot['phase'] == 'pilot'
                and pilot['images'] == 2 and pilot['jobs'] == 1 and pilot['observed_new'] == 380
                and pilot['extra_forwards'] == 190 and pilot['run'] == folder.name
                and pilot['order'] == keyset([s for s, _ in identities('pilot')])
                and hashfile(folder / 'index.json') == pilot['index_sha256']
                and hashfile(folder / 'scores.npy') == pilot['scores_sha256']
                and hashfile(folder / 'jobs.json') == pilot['jobs_sha256'], 'unsigned P16 pilot')
        parents[tag('pilot')] = hashfile(folder / 'accepted.json')
    return parents


def tasks(phase, folder, stamp, dependencies):
    cfg = hashfile(folder / 'config.json')
    locked = load(LOCK)['spec']['inputs']['banks']
    return {job_key(phase, ds, cat, first): dict(
                dataset=ds, category=cat, phase=phase, start=first, stop=stop,
                keys=keyset(groups()[ds, cat][first:stop]), reference=locked[f'{ds}/{cat}'],
                missing=missing(ds, cat), run=folder.name, folder=str(folder), config=cfg,
                protocol=hashfile(LOCK), experiment=stamp, gates=dependencies)
            for ds, cat, first, stop in partitions(phase)}


def job_key(phase, dataset, category, start):
    return f'en-{phase}-{dataset}-{category}-{start:03d}.json'


def submit(phase):
    stamp = check()
    require(wide_drain() == load(LOCK)['spec']['inputs']['p10_drain'], 'P10 release evidence changed')
    dependencies = gates(phase)
    folder = allocate(tag(phase), [run_dir(name).name for name in dependencies],
                      inputs=dependencies, phase=phase, experiment=stamp, protocol=hashfile(LOCK), arms=list(ARMS))
    plan = tasks(phase, folder, stamp, dependencies)
    immutable(folder / 'jobs.json', plan)
    return plan


def check_job(job, key, stamp):
    phase, ds, cat = (job[k] for k in ('phase', 'dataset', 'category'))
    folder = run_dir(tag(phase))
    scope = load(folder / 'config.json')['scope']
    first, stop = job['start'], job['stop']
    group = groups()[ds, cat][first:stop]
    require(job == load(folder / 'jobs.json')[key] and job['experiment'] == stamp == scope['experiment']
            and job['run'] == folder.name and job['folder'] == str(folder)
            and job['config'] == hashfile(folder / 'config.json')
            and job['protocol'] == scope['protocol'] == hashfile(LOCK)
            and job['gates'] == scope['inputs'] == gates(phase)
            and job['reference'] == load(LOCK)['spec']['inputs']['banks'][f'{ds}/{cat}']
            and job['missing'] == missing(ds, cat) and job['keys'] == keyset(group)
            and key == job_key(phase, ds, cat, first) and (ds, cat, first, stop) in set(partitions(phase))
            and scope['arms'] == list(ARMS), 'P16 launch mismatch')
    return group


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('static', 'seal', 'check'))
    action = parser.parse_args().action
    if action == 'static':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
        base = install()
        inputs = inspect_parents(base, include_wide=False)
        print('verified archives', {k: v for k, v in inputs.items() if k != 'banks'})
        print('products', len(inputs['banks']), 'images', len(identities('full')),
              'endpoints', len(ARMS), 'new', len(FRESH), 'missing', missing(*SHORT))
    elif action == 'seal':
        print('sealed', seal(), flush=True)
    else:
        install()
        print('checked', check(), flush=True)
