"""Rebuild the joined normal index and the FP64 response table from raw receipts."""
from pathlib import Path
import re
import time

import numpy as np

import en_plan as plan
import en_d1
from common6 import SELECTORS, digest, hashfile, keyset, load, require, run_dir
from contract6 import bank_source, packet, read_row, unpack
from design import ADDED, SHARED
from en_fleet import fleet
from en_routes import ENDPOINTS, FRESH, missing, response_arms
from en_session import SAME_INPUT, join_responses, parent_indexes, parent_rows
from response_audit import responses as p1_scores
from stages import array_file, immutable
from wide_fleet import unresolved

SHA = re.compile(r'[0-9a-f]{64}')


def validate_payload(row, job, sample, held, parents, bank):
    one_rec, five_rec, one, five = parents
    references = plan.groups()[sample['source'], sample['category']]
    remaining = references[:held] + references[held + 1:]
    wanted = response_arms(sample['source'], sample['category'])
    absent = missing(sample['source'], sample['category'])
    require(all(row[k] == sample[k] for k in SAME_INPUT) and row['image'] == sample['sha256']
            and row['held'] == held and row['run'] == job['run'] and row['phase'] == job['phase']
            and row['experiment'] == job['experiment'] and row['fingerprint'] == digest(job)
            and row['start'] < row['end'] and row['library'] == bank['sha256'] == job['reference']['bank']
            and row['bank'] == bank['bank_hash'] and row['mapping'] == one['mapping'] == five['mapping']
            and row['membership'] == keyset(remaining) and row['template'] == remaining[0]['id']
            and row['excluded'] == dict(id=sample['id'], group_id=sample['group_id'],
                                        merger_rows=[held * 576, (held + 1) * 576],
                                        block_rows=[held * 2304, (held + 1) * 2304])
            and row['sources'] == dict(p1=one_rec['sha'], p5=five_rec['sha'])
            and row['missing'] == absent == job['missing'], 'P16 image, input or whole-image exclusion')
    require(all(row['mapping'][k] == bank['order'][held][k]
                for k in ('input_hash', 'visual_hash', 'position_hash'))
            and set(row['outputs']) == set(wanted) == set(row['timings']['by_arm']), 'response inventory')
    joined, same = join_responses(one['outputs'], five['outputs'], row['outputs'])
    require(row['equal_sets'] == same and set(joined) == set(plan.ARMS) - absent.keys(), 'joined inventory')
    expected_replays = {arm: digest(row['outputs'][arm]) for arm in wanted} if held == 0 else {}
    require(row['repeats'] == expected_replays, 'missing or different reverse replay')
    trajectory = {a: joined[a]['selection_order'] for a in ENDPOINTS if a in joined}
    evidence = row['evidence']
    require(row['trajectory'] == digest(trajectory)
            and evidence['shared_orders'] == digest({a: trajectory[a] for a in SHARED})
            and set(evidence['maps']) == {*one['maps'], 'a2_block32', 'ref16'}
            and all(evidence['maps'][a] == v for a, v in one['maps'].items()),
            'selector or P1 map drift')
    require(set(evidence['a4_maps']) == {'16', '32', '64', '128', '256'}
            and set(evidence['a5_maps']) == {'1', '3', '5'}
            and set(evidence['nested']['local_windows']) == {'1', '3', '5'}
            and 0 <= evidence['nested']['pca_orthogonality'] <= 1.e-4, 'nested PCA/window evidence')
    middle = unpack(evidence['maps']['a2_block16'])
    ref16 = unpack(evidence['maps']['ref16'])
    alias_maps = {**{f'a4_rank{k}': v for k, v in evidence['a4_maps'].items()},
                  **{f'a5_side{k}': v for k, v in evidence['a5_maps'].items()},
                  **{k: v for k, v in evidence['maps'].items() if k != 'ref16'},
                  'ap192': packet(middle * (np.float32(.5) + np.float32(.5) * ref16))}
    require(set(row['diagnostics']) == (set(SELECTORS) | set(ADDED)) - absent.keys()
            and all(evidence['native_maps'].get(k) == digest(v) for k, v in alias_maps.items()),
            'missing selector diagnostics or changed native geometry')
    for maps in (evidence['maps'], evidence['a4_maps'], evidence['a5_maps']):
        require(all(unpack(value).dtype == np.float32 for value in maps.values()), 'non-FP32 selector map')
    for fields, keys in ((evidence, ('gram', 'loo_bank', 'nearest_indices', 'nearest_distances', 'distinct_indices')),
                         (evidence['nested'], ('pca_center', 'pca_basis', 'pca_spectrum', 'inner_loo'))):
        require(all(SHA.fullmatch(fields[key]) for key in keys), 'missing feature hash')
    require(all(SHA.fullmatch(v) for v in (*evidence['native_maps'].values(),
                                           *evidence['nested']['local_windows'].values())),
            'missing map or window hash')
    en_d1.verify(evidence, len(remaining), trajectory, row['diagnostics'])
    values = [joined[arm]['s'] if arm in joined else np.nan for arm in plan.ARMS]
    ancestry = dict(p1=one_rec, p5=five_rec, held=held, image=sample['sha256'], missing=absent)
    return values, ancestry, len(wanted), len(expected_replays)


def inspect_job(key, job, stamp):
    accepted = load(fleet.DONE / key)
    attempt = Path(accepted['attempt'])
    trace = attempt / 'done.json'
    done = load(trace)
    task = load(attempt / 'task.json')
    group = plan.check_job(job, key, stamp)
    require(attempt.parent == Path(job['folder']) / 'jobs' / key[:-5]
            and accepted['job'] == task['job'] == job and task['attempt'] == str(attempt)
            and accepted['fingerprint'] == task['fingerprint'] == done['fingerprint'] == digest(job)
            and accepted['sha256'] == hashfile(trace) and task['key'] == done['key'] == key
            and done['experiment'] == stamp and done['run'] == job['run'] and done['phase'] == job['phase']
            and done['dataset'] == job['dataset'] and done['category'] == job['category']
            and done['keys'] == job['keys'] and done['bank'] == job['reference']['bank']
            and done['images'] == len(done['rows']) == len(group)
            and done['physical'] == task['physical'] and done['uuid'] == task['uuid']
            and done['start'] >= accepted['created'] and done['end'] > done['start'], 'P16 shard receipt')
    identity = ['physical', 'uuid', 'fingerprint']
    for offset, (rec, sample) in enumerate(zip(done['rows'], group, strict=True)):
        path = Path(rec['path'])
        row = read_row(rec)
        origin = load(path.parent / 'task.json')
        begin = load(path.parent / 'begin.json')
        require(path.resolve().parent.parent == attempt.parent and path.name == f'{offset:04d}.json.gz'
                and load(path.with_name(path.name + '.ok')) == rec and rec['id'] == sample['id']
                and origin['key'] == key and origin['job'] == job
                and origin['attempt'] == str(path.parent) and begin['slot'] == origin['slot']
                and begin['state']['uuid'] == origin['uuid'] and begin['state']['pids'] == [begin['pid']]
                and all(origin[k] == row[k] for k in identity), 'misplaced attempt, row or GPU identity')
        yield rec, row, sample, job['start'] + offset


def verify_reuse():
    indexes = parent_indexes()
    _, five = plan.p5_confirmation.scores('normal', plan.p5.OMNI, plan.p5.check())
    one = {product: p1_scores(*product) for product in plan.groups()}
    banks = load(run_dir(plan.p1.TAG) / 'accepted.json')['products']
    total = aliases = 0
    for (s, held), controls in zip(plan.identities('full'), five, strict=True):
        product = s['source'], s['category']
        _, _, prior, challenge = parent_rows(s, plan.groups()[product], held,
                                            banks['/'.join(product)]['library'], indexes)
        scores, same = join_responses(prior['outputs'], challenge['outputs'])
        np.testing.assert_array_equal([scores[a]['s'] for a in plan.p1.ARMS], one[product][held])
        np.testing.assert_array_equal([scores[a]['s'] for a in plan.p5.ARMS], controls)
        total += len(scores)
        aliases += len(scores) - same
    require(total == 876 * 34, 'incomplete parent response matrix')
    print('verified reused P1/P5 responses', total, 'additional same-set responses', aliases, flush=True)


def read_join(phase):
    folder = run_dir(plan.tag(phase))
    receipt = load(folder / 'accepted.json')
    identities = plan.identities(phase)
    index = load(folder / 'index.json')
    path = folder / 'scores.npy'
    expected = {plan.reference_key(s, held) for s, held in identities}
    require(receipt['experiment'] == plan.check() and receipt['run'] == folder.name
            and receipt['phase'] == phase and receipt['order'] == keyset([s for s, _ in identities])
            and receipt['images'] == len(identities) and set(index) == expected
            and receipt['arms'] == list(plan.ARMS) and receipt['index_sha256'] == hashfile(folder / 'index.json')
            and receipt['scores_sha256'] == hashfile(path), 'unverified normal join')
    x = np.load(path, allow_pickle=False)
    mask = np.array([[a in missing(s['source'], s['category']) for a in plan.ARMS]
                     for s, _ in identities], dtype=bool)
    require(x.dtype == np.float64 and x.shape == mask.shape and np.array_equal(np.isnan(x), mask)
            and np.isfinite(x[~mask]).all(), 'normal score or absence changed')
    return receipt, index, x


def audit(phase, verify=False):
    base = plan.install()
    stamp = plan.check()
    folder = run_dir(plan.tag(phase))
    jobs = load(folder / 'jobs.json')
    require(jobs == plan.tasks(phase, folder, stamp, plan.gates(phase)) and not unresolved(fleet),
            'incomplete definitions or unresolved failed shards')
    refs = plan.identities(phase)
    ordered = [plan.reference_key(s, held) for s, held in refs]
    parents = parent_indexes()
    _, absolute_p5 = plan.p5_confirmation.scores('normal', plan.p5.OMNI, plan.p5.check())
    p5_values = {plan.reference_key(s, held): values
                 for (s, held), values in zip(plan.identities('full'), absolute_p5, strict=True)}
    index, scores, banks, p1_values = {}, {}, {}, {}
    new = extra = 0
    if phase == 'full':
        pilot_info, pilot_index, pilot_scores = read_join('pilot')
        index.update(pilot_index)
        for (s, i), values in zip(plan.identities('pilot'), pilot_scores, strict=True):
            scores[plan.reference_key(s, i)] = values
        new = pilot_info['observed_new']
        extra = pilot_info['extra_forwards']
    for n, (key, job) in enumerate(jobs.items(), start=1):
        product = job['dataset'], job['category']
        if product not in banks:
            location, sha = bank_source(*product, base)
            require(sha == job['reference']['metadata'], 'elected bank metadata changed')
            banks[product] = load(location / 'bank.json')
            p1_values[product] = p1_scores(*product)
        bank = banks[product]
        for rec, row, sample, held in inspect_job(key, job, stamp):
            k = plan.reference_key(sample, held)
            require(k not in index, 'identical normal image processed twice')
            ancestry = parent_rows(sample, plan.groups()[product], held, bank['sha256'], parents)
            values, bound, calls, repeats = validate_payload(row, job, sample, held, ancestry, bank)
            np.testing.assert_array_equal([values[plan.ARMS.index(a)] for a in plan.p1.ARMS],
                                          p1_values[product][held], err_msg=f'P1 score {k}')
            np.testing.assert_array_equal(values[-len(plan.p5.ARMS):], p5_values[k], err_msg=f'P5 score {k}')
            index[k] = dict(fresh=rec, **bound)
            scores[k] = values
            new += calls
            extra += repeats
        if n % 20 == 0:
            print('verified', phase, n, len(jobs), len(index), flush=True)
    wanted = 2 if phase == 'pilot' else 876
    expected_new = wanted * len(FRESH) - (2 if phase == 'pilot' else 12)
    expected_replay = (1 if phase == 'pilot' else 28) * len(FRESH) - 1
    require(len(ordered) == len(set(ordered)) == len(index) == len(scores) == wanted
            and set(ordered) == set(index) == set(scores)
            and new == expected_new and extra == expected_replay, 'normal completeness or call accounting')
    matrix = np.asarray([scores[k] for k in ordered], dtype=np.float64)
    mark = folder / 'accepted.json'
    if verify:
        require(mark.is_file() and (folder / 'index.json').is_file(), 'acceptance required')
    result = dict(run=folder.name, phase=phase, experiment=stamp, images=wanted, jobs=len(jobs),
                  arm_count=len(plan.ARMS), arms=list(plan.ARMS), order=keyset([s for s, _ in refs]),
                  observed_new=new, extra_forwards=extra, observed_p1=wanted * len(plan.p1.ARMS),
                  observed_p5=wanted * len(plan.p5.ARMS), missing=int(np.isnan(matrix).sum()),
                  jobs_sha256=hashfile(folder / 'jobs.json'), index_sha256=immutable(folder / 'index.json', index),
                  scores_sha256=array_file(folder / 'scores.npy', matrix, verify),
                  sealed=load(mark)['sealed'] if mark.is_file() else time.time())
    require(stamp == plan.check(), 'P16 changed during audit')
    immutable(mark, result)
    read_join(phase)
    print('accepted', phase, wanted, new, extra, result['missing'], hashfile(mark), flush=True)
    return result
