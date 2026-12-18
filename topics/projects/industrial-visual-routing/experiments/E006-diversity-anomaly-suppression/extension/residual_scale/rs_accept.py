"""Rebuild P25 selectors from exact GPU geometry and sign the aligned score table."""

import math
import os
from pathlib import Path
import time

import numpy as np

from extension.residual_scale import rs_plan as plan
from extension.residual_scale.rs_fleet import fleet
from extension.residual_scale.rs_session import Parents, check_geometry, choose, witness_evidence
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
            == record['geometry_exact_orders'] and record['witness_orders'] == len(rows) * len(plan.anchors())
            and tuple(record['arms']) == columns
            and record['protocol'] == plan.file_hash(plan.LOCK)
            and record['jobs_sha256'] == plan.file_hash(folder / 'jobs.json'), 'not an accepted P25 phase')
    if phase in ('cal', 'test'):
        cuts = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        require(record['cuts_sha256'] == plan.file_hash(cuts) and not cuts.stat().st_mode & 0o222,
                'changed P25 cutoffs')
        if phase == 'test':
            require(record['parents'][str(cuts)] == record['cuts_sha256'], 'test cutoff gate mismatch')
    return folder, record, rows, columns


def load_scores(phase, ds, stamp=None):
    """Return signed (query, FP64 scores), in declared ALL + ARMS or ARMS order."""
    folder, record, rows, columns = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'scores.npy'
    require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == record['scores_sha256'],
            'changed P25 score table')
    scores = np.load(path, mmap_mode='r', allow_pickle=False)
    require(scores.dtype == np.float64 and scores.shape == (len(rows), len(columns))
            and np.isfinite(scores).all(), 'P25 response matrix geometry')
    return [sample for sample, _ in rows], scores


def load_index(phase, ds, stamp=None):
    """Return the signed index of raw FP32 geometry and readout receipts."""
    folder, record, rows, _ = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'index.json'
    require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == record['index_sha256'],
            'changed P25 raw index')
    index = load(path)
    keys = {plan.reference_key(sample, held) for sample, held in rows}
    require(len(index) == len(rows) and set(index) == keys, 'incomplete P25 raw index')
    return index


def validate_payload(row, sample, held, job, expected, fp, *, router=None, device='cuda'):
    require(identity(sample, row) and row['held'] == expected['held'] == held
            and row['phase'] == job['phase'] and row['run'] == job['run']
            and row['experiment'] == job['experiment'] and row['fingerprint'] == fp
            and row['mapping'] == expected['mapping'] and row['bank'] == expected['bank']
            and row['library'] == expected['library'] == job['reference']['bank']
            and row['normal'] == expected['normal'] and row['bindings'] == expected['bindings']
            and row['start'] < row['end'], 'P25 sample, input or ancestry mismatch')
    evidence, neighbors = row['geometry'], row['neighbors']
    check_geometry(evidence, neighbors, expected, router=router, device=device)
    orders, diagnostics = choose(evidence, router)
    router = plan.selector() if router is None else router
    arms = tuple(router.ARMS)
    witnesses = witness_evidence(orders, diagnostics, expected, names=router.ANCHORS)
    outputs, timings = row['outputs'], row['timings']
    require(set(outputs) == set(timings['by_arm']) == set(arms)
            and tuple(row['forward_order']) == arms and encode(row['diagnostics']) == encode(diagnostics)
            and row['witnesses'] == witnesses
            and all(outputs[arm]['selection_order'] == orders[arm].tolist() for arm in arms),
            'P25 selector diagnostics, anchors or selection order mismatch')
    require(all(math.isfinite(v) and v > 0 for v in timings['by_arm'].values())
            and all(math.isfinite(timings[k]) and timings[k] >= 0
                    for k in ('input', 'routing', 'readout', 'reverse')), 'invalid P25 timing')
    same = same_set_evidence(expected['controls'], outputs)
    require(row['same_sets'] == same, 'P25 same-input evidence changed')
    reversed_arms = tuple(reversed(arms)) if plan.reverse_required(sample, job['phase'], held) else ()
    repeats = {arm: digest(outputs[arm]) for arm in reversed_arms}
    reverse = dict(geometry_sha256=evidence['sha256'], neighbors_sha256=digest(neighbors),
                   witnesses_sha256=digest(witnesses)) if repeats else None
    require(row['repeats'] == repeats and tuple(row['reverse_order']) == reversed_arms
            and row['reverse'] == reverse, 'P25 reverse response receipt mismatch')
    aliases = same['aliases']
    anchor_names = set(router.ANCHORS)
    matching_pairs = sum(len(anchor_names.intersection(others)) for others in aliases.values())
    return ([outputs[arm]['s'] for arm in arms], len(repeats),
            sum(bool(others) for others in aliases.values()), matching_pairs)


def _origin(path, key, job, fp, inventory, authorization):
    task = plan.read(path / 'task.json')
    begin = plan.read(path / 'begin.json')
    slot_name = task['slot']
    require(slot_name == Path(slot_name).name and slot_name.startswith(f"g{task['physical']}-"),
            'invalid P25 device slot')
    slot = fleet.SLOTS / slot_name
    start = plan.read(slot / 'start.json')
    before = plan.read(slot / 'before.json')
    pid = plan.read(slot / 'pid.json')['pid']
    sources = plan.operational_sources()
    command = before['command']
    close = slot / 'end.json'
    end = plan.read(close)['end'] if close.is_file() else float('inf')
    require(task['attempt'] == str(path) and task['key'] == key and task['job'] == job
            and task['fingerprint'] == fp and slot_name == begin['slot']
            and start['physical'] == before['physical'] == task['physical']
            and start['uuid'] == before['state']['uuid'] == task['uuid'] == begin['state']['uuid']
            == inventory[str(task['physical'])]['uuid']
            and before['authorization'] == authorization and before['sources'] == sources
            and before['lane_sha'] == sources['../operations/lane6.py']
            and Path(command[-2]).resolve() == plan.DIR / 'lane6.py' and Path(command[-1]) == slot
            and not before['state']['pids'] and pid == before['pid'] == begin['pid']
            and begin['state']['pids'] == [pid]
            and start['start'] <= before['time'] <= begin['time'] < end,
            'P25 GPU binding or process provenance mismatch')
    return task, begin, end


def _rows(done, task, group, key, job, inventory, authorization, logs):
    elected = Path(task['attempt'])
    parents = {}
    for i, (receipt, sample) in enumerate(zip(done['rows'], group, strict=True)):
        path = Path(receipt['path'])
        attempt = path.parent
        require(path.resolve() == path and attempt.parent == elected.parent
                and path.name == f'{i:04d}.json.gz' and receipt['id'] == sample['id']
                and receipt['fingerprint'] == task['fingerprint']
                and receipt == plan.read(path.with_name(path.name + '.ok')), 'P25 row receipt or shard offset')
        if attempt not in parents:
            parents[attempt] = _origin(attempt, key, job, task['fingerprint'], inventory, authorization)
            log = attempt / 'worker.log'
            logs[str(log)] = plan.file_hash(log)
        origin, begin, end = parents[attempt]
        if attempt != elected:
            require(begin['time'] < done['start'], 'P25 row came from a future attempt')
        row = read_row(receipt)
        require(row['physical'] == origin['physical'] and row['uuid'] == origin['uuid']
                and begin['time'] <= row['start'] < row['end'] <= min(done['end'], end),
                'P25 row failed physical-device or attempt timing provenance')
        held = job['start'] + i if job['phase'] == 'normal' else None
        yield receipt, row, sample, held


def inspect_job(key, job, stamp, inventory, authorization, logs):
    elected = plan.read(fleet.DONE / key)
    attempt = Path(elected['attempt'])
    require(attempt.resolve() == attempt and attempt.parent == Path(job['folder']) / 'jobs' / key[:-5],
            'wrong elected P25 attempt location')
    path = attempt / 'done.json'
    require(elected['sha256'] == plan.file_hash(path), 'changed elected P25 completion')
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
            and 0 < done['peak_allocated'] <= done['peak_reserved'], 'P25 job completion mismatch')
    log = attempt / 'worker.log'
    logs[str(log)] = plan.file_hash(log)
    return done, _rows(done, task, group, key, job, inventory, authorization, logs)


def calibration(folder, ds, query, matrix, verify):
    score_columns = plan.columns('cal')
    cuts = calibrate(ds, query, matrix, arm_ids=score_columns)
    for tag, columns in ((plan.site_plan.original('cal', ds), ALL),
                         (plan.wc_plan.tag('cal', ds), plan.wc_plan.columns('cal'))):
        archived = read_calibration(run_dir(tag) / 'cuts.json')
        require(archived.arm_ids == columns and cuts.arm_ids == score_columns
                and archived.cuts.keys() == cuts.cuts.keys()
                and all(cuts.cuts[cat][arm] == row[arm] for cat, row in archived.cuts.items() for arm in ALL),
                'P25 inherits different ALL cutoffs')
    path = folder / 'cuts.json'
    if not path.is_file() and not verify:
        write_calibration(path, cuts)
        path.chmod(0o400)
    require(read_calibration(path) == cuts and not path.stat().st_mode & 0o222,
            'unsigned or changed P25 calibration')
    return dict(cuts_sha256=plan.file_hash(path), thresholds=len(cuts.rows), calibration_sha256=cuts.digest)


def _reused_smoke(ds, stamp, parents, positions, index, matrix):
    """In dev, inherit the exact 16 accepted smoke rows, including any reverse evidence."""
    _, accepted, _, _ = _accepted('smoke', ds, stamp)
    smoke_index = load_index('smoke', ds, stamp)
    samples, values = load_scores('smoke', ds, stamp)
    smoke_e006, smoke_f155, *_ = parents.phase_data('smoke', ds)
    dev_e006, dev_f155, *_ = parents.phase_data('dev', ds)
    for sample, scores in zip(samples, values, strict=True):
        key = sample['id']
        require(key not in index and smoke_e006[key] == dev_e006[key] and smoke_f155[key] == dev_f155[key],
                'P25 smoke receipt does not match its signed dev parent')
        np.testing.assert_array_equal(matrix[positions[key], :len(ALL)], scores[:len(ALL)])
        index[key] = smoke_index[key]
        matrix[positions[key]] = scores
    require(len(smoke_index) == 16, 'incomplete P25 smoke reuse')
    return accepted


def audit(phase, ds, verify=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only P25 acceptance')
    stamp = plan.check()
    folder = run_dir(plan.tag(phase, ds))
    mark = folder / 'accepted.json'
    if verify:
        require(mark.is_file(), 'P25 acceptance required before verification')
    scope = plan.read(folder / 'config.json')
    bound = plan.gates(phase, ds, stamp)
    jobs = plan.read(folder / 'jobs.json')
    require(jobs == plan.tasks(phase, ds, stamp, folder, bound), 'P25 shard list changed')
    inventory = plan.read(fleet.F / 'inventory.json')
    protocols = plan.read(plan.LOCK)['spec']['parents']
    parents = Parents(protocols, Archive(validate=True))
    rows = plan.identities(phase, ds)
    query = [sample for sample, _ in rows]
    ids = [plan.reference_key(sample, held) for sample, held in rows]
    positions = {key: i for i, key in enumerate(ids)}
    columns = plan.columns(phase)
    matrix = np.full((len(ids), len(columns)), np.nan, dtype=np.float64)
    n_controls = 0 if phase == 'normal' else len(ALL)
    if n_controls:
        _, _, _, signed_scores, _ = parents.phase_data(phase, ds)
        matrix[:, :n_controls] = signed_scores
    require(len(positions) == len(rows), 'duplicate P25 IDs')

    index, logs = {}, {}
    repeats = aliases = matching_arms = matching_images = peak = reserved = 0
    start, end = float('inf'), 0.
    for i, (key, job) in enumerate(jobs.items(), 1):
        done, records = inspect_job(key, job, stamp, inventory, scope['authorization'], logs)
        start, end = min(start, done['start']), max(end, done['end'])
        peak, reserved = max(peak, done['peak_allocated']), max(reserved, done['peak_reserved'])
        for receipt, row, sample, held in records:
            sid = plan.reference_key(sample, held)
            require(sid not in index, 'P25 identity counted twice')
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
            print('verified P25', phase, ds, i, len(jobs), len(index), flush=True)
    observed = len(index)
    repeat_images = {'smoke': 2, 'normal': 28}.get(phase, 0)
    require(observed == sum(job['stop'] - job['start'] for job in jobs.values())
            and repeats == repeat_images * len(plan.arms()), 'wrong P25 new image or reverse count')
    smoke = _reused_smoke(ds, stamp, parents, positions, index, matrix) if phase == 'dev' else {}
    require(set(index) == set(ids) and np.isfinite(matrix).all(), 'incomplete P25 response matrix')
    stats = calibration(folder, ds, query, matrix, verify) if phase == 'cal' else {}
    if phase == 'test':
        path = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        accepted_cal = plan.read(path.with_name('accepted.json'))
        require(scope['created'] >= accepted_cal['sealed'] and start >= scope['created'],
                'P25 test predates signed calibration')
        stats['cuts_sha256'] = bound[str(path)]
    require(stamp == plan.check() and bound == plan.gates(phase, ds, stamp), 'P25 gates changed')
    index_path = folder / 'index.json'
    if verify:
        require(encode(plan.read(index_path)) == encode(index), 'P25 raw index changed')
        index_hash = plan.file_hash(index_path)
    else:
        index_hash = immutable(index_path, index)
    record = dict(experiment=stamp, run=folder.name, phase=phase, dataset=ds, images=len(ids),
                  arms=list(columns), order=plan.query_keys(phase, ds), jobs=len(jobs),
                  images_new=observed, scored_new=observed * len(plan.arms()), extra_forwards=repeats,
                  equivalent_new_arms=aliases, geometry_exact_orders=len(index),
                  geometry_exact_orders_new=observed, witness_orders=len(index) * len(plan.anchors()),
                  witness_orders_new=observed * len(plan.anchors()),
                  witness_same_input_pairs_new=matching_arms, witness_same_input_images_new=matching_images,
                  witness_same_input_pairs=matching_arms + smoke.get('witness_same_input_pairs', 0),
                  witness_same_input_images=matching_images + smoke.get('witness_same_input_images', 0),
                  worker_logs=logs,
                  start=start, end=end, peak_allocated=peak, peak_reserved=reserved,
                  parents=bound, protocol=plan.file_hash(plan.LOCK), jobs_sha256=plan.file_hash(folder / 'jobs.json'),
                  index_sha256=index_hash, scores_sha256=array_file(folder / 'scores.npy', matrix, verify),
                  sealed=plan.read(mark)['sealed'] if mark.is_file() else time.time(), **stats)
    if verify:
        require(plan.read(mark) == record, 'P25 acceptance record changed')
    else:
        immutable(mark, record)
    load_scores(phase, ds, stamp)
    load_index(phase, ds, stamp)
    print('accepted P25', phase, ds, observed, len(ids), repeats, plan.file_hash(mark), flush=True)
    return record
