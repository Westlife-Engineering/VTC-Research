"""Recompute P19 selectors from raw Gram receipts and sign the aligned score table."""

import math
import os
from pathlib import Path
import time

import numpy as np

from extension.spatial_coverage import wc_plan as plan
from extension.spatial_coverage.wc_fleet import fleet
from extension.spatial_coverage.wc_session import Parents, choose, p5_evidence, unpack_gram
from common6 import ALL, digest, encode, load, require, run_dir
from contract6 import read_row
from history6 import Archive
from site_session import identity, same_set_evidence
from stages import array_file, immutable
from statistics6 import calibrate, read_calibration, write_calibration


def _accepted(phase, ds, stamp):
    folder = run_dir(plan.tag(phase, ds))
    path = folder / 'accepted.json'
    record = plan.read(path)
    rows = plan.identities(phase, ds)
    columns = plan.columns(phase)
    require(not path.stat().st_mode & 0o222 and record['experiment'] == stamp
            and record['phase'] == phase and record['dataset'] == ds and record['run'] == folder.name
            and record['order'] == plan.query_keys(phase, ds) and record['images'] == len(rows)
            == record['gram_exact_orders'] and tuple(record['arms']) == columns
            and record['protocol'] == plan.file_hash(plan.LOCK)
            and record['jobs_sha256'] == plan.file_hash(folder / 'jobs.json'), 'not an accepted P19 phase')
    if phase in ('cal', 'test'):
        cuts = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        require(record['cuts_sha256'] == plan.file_hash(cuts) and not cuts.stat().st_mode & 0o222,
                'changed P19 cutoffs')
        if phase == 'test':
            require(record['parents'][str(cuts)] == record['cuts_sha256'], 'test cutoff gate mismatch')
    return folder, record, rows, columns


def load_scores(phase, ds, stamp=None):
    """Return signed (query, FP64 scores), in declared ALL + ARMS or ARMS order."""
    folder, record, rows, columns = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'scores.npy'
    require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == record['scores_sha256'],
            'changed P19 score table')
    scores = np.load(path, mmap_mode='r', allow_pickle=False)
    require(scores.dtype == np.float64 and scores.shape == (len(rows), len(columns))
            and np.isfinite(scores).all(), 'P19 response matrix geometry')
    return [sample for sample, _ in rows], scores


def load_index(phase, ds, stamp=None):
    """Return the signed index of raw Gram and readout receipts."""
    folder, record, rows, _ = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'index.json'
    require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == record['index_sha256'],
            'changed P19 raw index')
    index = load(path)
    keys = {plan.reference_key(sample, held) for sample, held in rows}
    require(len(index) == len(rows) and set(index) == keys, 'incomplete P19 raw index')
    return index


def validate_payload(row, sample, held, job, expected, fp, *, router=None, plain_facility=None):
    require(identity(sample, row) and row['held'] == expected['held'] == held
            and row['phase'] == job['phase'] and row['run'] == job['run']
            and row['experiment'] == job['experiment'] and row['fingerprint'] == fp
            and row['mapping'] == expected['mapping'] and row['bank'] == expected['bank']
            and row['library'] == expected['library'] == job['reference']['bank']
            and row['normal'] == expected['normal'] and row['bindings'] == expected['bindings']
            and row['start'] < row['end'], 'P19 sample, input or ancestry mismatch')
    gram = unpack_gram(row['gram'])
    orders, diagnostics = choose(gram, expected['ap'], expected['signal'], router)
    arms = plan.arms() if router is None else tuple(router.ARMS)
    outputs, timings = row['outputs'], row['timings']
    require(set(outputs) == set(timings['by_arm']) == set(arms)
            and tuple(row['forward_order']) == arms and encode(row['diagnostics']) == encode(diagnostics)
            and all(outputs[arm]['selection_order'] == orders[arm].tolist() for arm in arms),
            'P19 selector diagnostics or selection order mismatch')
    require(all(math.isfinite(v) and v > 0 for v in timings['by_arm'].values())
            and all(math.isfinite(timings[k]) and timings[k] >= 0
                    for k in ('input', 'routing', 'readout', 'reverse')), 'invalid P19 timing')
    same = same_set_evidence(expected['controls'], outputs)
    plain = p5_evidence(gram, expected, {arm: outputs[arm] for arm in arms}, plain_facility)
    require(row['same_sets'] == same and row['p5_plain'] == plain, 'P19 same-input evidence changed')
    reversed_arms = tuple(reversed(arms)) if plan.reverse_required(sample, job['phase'], held) else ()
    repeats = {arm: digest(outputs[arm]) for arm in reversed_arms}
    require(row['repeats'] == repeats and tuple(row['reverse_order']) == reversed_arms
            and row['reverse_gram_sha256'] == (row['gram']['sha256'] if repeats else None),
            'P19 reverse response receipt mismatch')
    return ([outputs[arm]['s'] for arm in arms], len(repeats),
            sum(bool(aliases) for aliases in same['aliases'].values()), len(plain['same_inputs']))


def _origin(path, key, job, fp, inventory, authorization):
    task = plan.read(path / 'task.json')
    begin = plan.read(path / 'begin.json')
    slot_name = task['slot']
    require(slot_name == Path(slot_name).name and slot_name.startswith(f"g{task['physical']}-"),
            'invalid P19 device slot')
    slot = fleet.SLOTS / slot_name
    start = plan.read(slot / 'start.json')
    before = plan.read(slot / 'before.json')
    pid = plan.read(slot / 'pid.json')['pid']
    close = slot / 'end.json'
    end = plan.read(close)['end'] if close.is_file() else float('inf')
    require(task['attempt'] == str(path) and task['key'] == key and task['job'] == job
            and task['fingerprint'] == fp and slot_name == begin['slot']
            and start['physical'] == before['physical'] == task['physical']
            and start['uuid'] == before['state']['uuid'] == task['uuid'] == begin['state']['uuid']
            == inventory[str(task['physical'])]['uuid']
            and before['authorization'] == authorization and before['lane_sha'] == before['sources']['lane6.py']
            and not before['state']['pids'] and pid == before['pid'] == begin['pid']
            and begin['state']['pids'] == [pid]
            and start['start'] <= before['time'] <= begin['time'] < end,
            'P19 GPU binding or process provenance mismatch')
    return task, begin, end


def _rows(done, task, group, key, job, inventory, authorization):
    elected = Path(task['attempt'])
    parents = {}
    for i, (receipt, sample) in enumerate(zip(done['rows'], group, strict=True)):
        path = Path(receipt['path'])
        attempt = path.parent
        require(path.resolve() == path and attempt.parent == elected.parent
                and path.name == f'{i:04d}.json.gz' and receipt['id'] == sample['id']
                and receipt['fingerprint'] == task['fingerprint']
                and receipt == plan.read(path.with_name(path.name + '.ok')), 'P19 row receipt or shard offset')
        if attempt not in parents:
            parents[attempt] = _origin(attempt, key, job, task['fingerprint'], inventory, authorization)
        origin, begin, end = parents[attempt]
        if attempt != elected:
            require(begin['time'] < done['start'], 'P19 row came from a future attempt')
        row = read_row(receipt)
        require(row['physical'] == origin['physical'] and row['uuid'] == origin['uuid']
                and begin['time'] <= row['start'] < row['end'] <= min(done['end'], end),
                'P19 row failed physical-device or attempt timing provenance')
        held = job['start'] + i if job['phase'] == 'normal' else None
        yield receipt, row, sample, held


def inspect_job(key, job, stamp, inventory, authorization):
    elected = plan.read(fleet.DONE / key)
    attempt = Path(elected['attempt'])
    require(attempt.resolve() == attempt and attempt.parent == Path(job['folder']) / 'jobs' / key[:-5],
            'wrong elected P19 attempt location')
    path = attempt / 'done.json'
    require(elected['sha256'] == plan.file_hash(path), 'changed elected P19 completion')
    done = plan.read(path)
    fp = digest(job)
    task, begin, end = _origin(attempt, key, job, fp, inventory, authorization)
    group = plan.check_job(job, key, stamp)
    require(elected['job'] == job and elected['fingerprint'] == done['fingerprint'] == fp
            and done['key'] == key and done['phase'] == job['phase'] and done['run'] == job['run']
            and done['experiment'] == stamp and done['dataset'] == job['dataset']
            and done['category'] == job['category'] and done['keys'] == job['keyset']
            and done['bank'] == job['reference']['bank'] and done['physical'] == task['physical']
            and done['uuid'] == task['uuid'] and done['pid'] == begin['pid']
            and done['images'] == len(done['rows']) == len(group)
            and elected['created'] <= begin['time'] <= done['start'] < done['end'] <= end
            and 0 < done['peak_allocated'] <= done['peak_reserved'], 'P19 job completion mismatch')
    return done, _rows(done, task, group, key, job, inventory, authorization)


def calibration(folder, ds, query, matrix, verify):
    score_columns = plan.columns('cal')
    cuts = calibrate(ds, query, matrix, arm_ids=score_columns)
    p17 = read_calibration(run_dir(plan.site_plan.tag('cal', ds)) / 'cuts.json')
    require(tuple(p17.arm_ids) == plan.site_plan.SCORED and cuts.arm_ids == score_columns
            and all(cuts.cuts[cat][arm] == row[arm] for cat, row in p17.cuts.items() for arm in ALL),
            'P19 inherits different ALL cutoffs')
    path = folder / 'cuts.json'
    if not path.is_file() and not verify:
        write_calibration(path, cuts)
        path.chmod(0o400)
    require(read_calibration(path) == cuts and not path.stat().st_mode & 0o222,
            'unsigned or changed P19 calibration')
    return dict(cuts_sha256=plan.file_hash(path), thresholds=len(cuts.rows), calibration_sha256=cuts.digest)


def _reused_smoke(ds, stamp, parents, positions, index, matrix):
    """In dev, inherit the exact 16 accepted smoke rows, including any reverse evidence."""
    _, accepted, _, _ = _accepted('smoke', ds, stamp)
    smoke_index = load_index('smoke', ds, stamp)
    samples, values = load_scores('smoke', ds, stamp)
    smoke_site, smoke_p5, *_ = parents.phase_data('smoke', ds)
    dev_site, dev_p5, *_ = parents.phase_data('dev', ds)
    for sample, scores in zip(samples, values, strict=True):
        key = sample['id']
        require(key not in index and smoke_site[key] == dev_site[key] and smoke_p5[key] == dev_p5[key],
                'P19 smoke receipt does not match its signed dev parent')
        np.testing.assert_array_equal(matrix[positions[key], :len(ALL)], scores[:len(ALL)])
        index[key] = smoke_index[key]
        matrix[positions[key]] = scores
    require(len(smoke_index) == 16, 'incomplete P19 smoke reuse')
    return accepted


def audit(phase, ds, verify=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only P19 acceptance')
    stamp = plan.check()
    folder = run_dir(plan.tag(phase, ds))
    mark = folder / 'accepted.json'
    if verify:
        require(mark.is_file(), 'P19 acceptance required before verification')
    scope = plan.read(folder / 'config.json')
    bound = plan.gates(phase, ds, stamp)
    jobs = plan.read(folder / 'jobs.json')
    require(jobs == plan.tasks(phase, ds, stamp, folder, bound), 'P19 shard list changed')
    inventory = plan.read(fleet.F / 'inventory.json')
    protocols = plan.read(plan.LOCK)['spec']['parents']
    base = plan.site_plan.original_stamp()
    parents = Parents(protocols['p17'], protocols['p5'], base, Archive(validate=True))
    rows = plan.identities(phase, ds)
    query = [sample for sample, _ in rows]
    ids = [plan.reference_key(sample, held) for sample, held in rows]
    positions = {key: i for i, key in enumerate(ids)}
    columns = plan.columns(phase)
    matrix = np.full((len(ids), len(columns)), np.nan, dtype=np.float64)
    n_controls = 0 if phase == 'normal' else len(ALL)
    if n_controls:
        _, _, _, signed_scores, _ = parents.phase_data(phase, ds)
        matrix[:, :n_controls] = signed_scores[:, :n_controls]
    require(len(positions) == len(rows), 'duplicate P19 IDs')

    index = {}
    repeats = aliases = matching_arms = matching_images = peak = reserved = 0
    start, end = float('inf'), 0.
    for i, (key, job) in enumerate(jobs.items(), 1):
        done, records = inspect_job(key, job, stamp, inventory, scope['authorization'])
        start, end = min(start, done['start']), max(end, done['end'])
        peak, reserved = max(peak, done['peak_allocated']), max(reserved, done['peak_reserved'])
        for receipt, row, sample, held in records:
            sid = plan.reference_key(sample, held)
            require(sid not in index, 'P19 identity counted twice')
            expected = parents.get(sample, phase, held)
            values, replayed, equivalent, matches = validate_payload(
                row, sample, held, job, expected, done['fingerprint'])
            matrix[positions[sid], n_controls:] = values
            repeats += replayed
            aliases += equivalent
            matching_arms += matches
            matching_images += bool(matches)
            index[sid] = receipt
        if i % 10 == 0:
            print('verified P19', phase, ds, i, len(jobs), len(index), flush=True)
    observed = len(index)
    repeat_images = {'smoke': 2, 'normal': 28}.get(phase, 0)
    require(observed == sum(job['stop'] - job['start'] for job in jobs.values())
            and repeats == repeat_images * len(plan.arms()), 'wrong P19 new image or reverse count')
    smoke = _reused_smoke(ds, stamp, parents, positions, index, matrix) if phase == 'dev' else {}
    require(set(index) == set(ids) and np.isfinite(matrix).all(), 'incomplete P19 response matrix')
    stats = calibration(folder, ds, query, matrix, verify) if phase == 'cal' else {}
    if phase == 'test':
        path = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        stats['cuts_sha256'] = bound[str(path)]
    require(stamp == plan.check() and bound == plan.gates(phase, ds, stamp), 'P19 gates changed')
    index_path = folder / 'index.json'
    if verify:
        require(encode(plan.read(index_path)) == encode(index), 'P19 raw index changed')
        index_hash = plan.file_hash(index_path)
    else:
        index_hash = immutable(index_path, index)
    record = dict(experiment=stamp, run=folder.name, phase=phase, dataset=ds, images=len(ids),
                  arms=list(columns), order=plan.query_keys(phase, ds), jobs=len(jobs),
                  images_new=observed, scored_new=observed * len(plan.arms()), extra_forwards=repeats,
                  equivalent_new_arms=aliases, gram_exact_orders=len(index), gram_exact_orders_new=observed,
                  p5_same_input_pairs_new=matching_arms, p5_same_input_images_new=matching_images,
                  p5_same_input_pairs=matching_arms + smoke.get('p5_same_input_pairs', 0),
                  p5_same_input_images=matching_images + smoke.get('p5_same_input_images', 0),
                  start=start, end=end, peak_allocated=peak, peak_reserved=reserved,
                  parents=bound, protocol=plan.file_hash(plan.LOCK), jobs_sha256=plan.file_hash(folder / 'jobs.json'),
                  index_sha256=index_hash, scores_sha256=array_file(folder / 'scores.npy', matrix, verify),
                  sealed=plan.read(mark)['sealed'] if mark.is_file() else time.time(), **stats)
    if verify:
        require(plan.read(mark) == record, 'P19 acceptance record changed')
    else:
        immutable(mark, record)
    load_scores(phase, ds, stamp)
    load_index(phase, ds, stamp)
    print('accepted P19', phase, ds, observed, len(ids), repeats, plan.file_hash(mark), flush=True)
    return record
