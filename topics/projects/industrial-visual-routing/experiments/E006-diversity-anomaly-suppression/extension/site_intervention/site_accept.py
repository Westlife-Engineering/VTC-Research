"""Rebuild SITE response tables, prove raw geometry and sign phase acceptance."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import time

import numpy as np

import site_plan as plan
import site_routes as routes
from common6 import ALL, digest, hashfile, keyset, load, require, run_dir
from contract6 import packet, read_row
from history6 import Archive
from site_fleet import ROOT, fleet
from site_session import Parents, identity, same_set_evidence
from stage6 import load_scores as original_scores
from stages import array_file, immutable
from statistics6 import calibrate, read_calibration, write_calibration


def _accepted(phase, ds, stamp):
    folder = run_dir(plan.tag(phase, ds))
    record = load(folder / 'accepted.json')
    rows = plan.identities(phase, ds)
    query = [s for s, _ in rows]
    ids = [plan.reference_key(s, held) for s, held in rows]
    columns = routes.ARMS if phase == 'normal' else plan.SCORED
    require(record['experiment'] == stamp and record['phase'] == phase and record['dataset'] == ds
            and record['run'] == folder.name and record['images'] == len(rows)
            and record['jobs_sha256'] == hashfile(folder / 'jobs.json') and record['order'] == keyset(query)
            and tuple(record['arms']) == columns, 'not an accepted SITE phase')
    if phase in ('cal', 'test'):
        path = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        require(record['cuts_sha256'] == hashfile(path) and not path.stat().st_mode & 0o222,
                'changed accepted SITE cutoffs')
        if phase == 'test':
            require(record['parents'][str(path)] == record['cuts_sha256'], 'test cutoff gate mismatch')
    return folder, record, query, ids, columns


def load_scores(phase, ds, stamp=None):
    """Return signed (query, FP64 scores), with 120 query or 56 normal columns."""
    folder, rec, query, _, columns = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'scores.npy'
    require(hashfile(path) == rec['scores_sha256'], 'changed SITE response matrix')
    scores = np.load(path, mmap_mode='r', allow_pickle=False)
    require(scores.dtype == np.float64 and scores.shape == (len(query), len(columns))
            and np.isfinite(scores).all(), 'SITE response matrix geometry')
    return query, scores


def load_index(phase, ds, stamp=None):
    """Return accepted read_row receipts indexed by ID or dataset/category/held for normal."""
    folder, rec, _, ids, _ = _accepted(phase, ds, plan.check() if stamp is None else stamp)
    path = folder / 'index.json'
    require(hashfile(path) == rec['index_sha256'], 'changed SITE raw index')
    index = load(path)
    require(len(index) == len(ids) and set(index) == set(ids), 'incomplete SITE raw index')
    return index


def validate_payload(row, sample, held, job, expected):
    require(identity(sample, row) and row['held'] == expected['held'] == held
            and row['phase'] == job['phase'] and row['run'] == job['run']
            and row['experiment'] == job['experiment'] and row['fingerprint'] == digest(job)
            and row['mapping'] == expected['mapping'] and row['bank'] == expected['bank']
            and row['library'] == expected['library'] == job['reference']['bank']
            and row['normal'] == expected['normal'] and row['ancestry'] == expected['ancestry']
            and row['start'] < row['end'], 'wrong SITE inputs, ancestry or held image')
    baseline = row['baseline']
    np.testing.assert_array_equal(baseline['order'], expected['order'])
    require(baseline['ap'] == packet(expected['ap']) and baseline['signal'] == packet(expected['signal'])
            and baseline['top6'] == expected['baseline_top6'], 'wrong AP192 or U53 evidence')
    orders, diagnostics = routes.choose(expected['ap'], expected['signal'])
    outputs = row['outputs']
    timings = row['timings']
    require(set(outputs) == set(timings['by_arm']) == set(orders) == set(routes.ARMS)
            and tuple(row['forward_order']) == routes.ARMS and row['diagnostics'] == diagnostics
            and all(outputs[a]['selection_order'] == orders[a].tolist() for a in routes.ARMS),
            'SITE selector diagnostics or response order mismatch')
    require(all(math.isfinite(v) and v > 0 for v in timings['by_arm'].values())
            and all(math.isfinite(timings[k]) and timings[k] >= 0
                    for k in ('input', 'routing', 'readout', 'reverse')), 'invalid SITE timing')
    same = same_set_evidence(expected['controls'], outputs)
    require(row['same_sets'] == same, 'same-set response evidence changed')
    reversed_arms = tuple(reversed(routes.ARMS)) if plan.reverse_required(sample, job['phase'], held) else ()
    repeats = {a: digest(outputs[a]) for a in reversed_arms}
    require(row['repeats'] == repeats and tuple(row['reverse_order']) == reversed_arms,
            'wrong independent reverse calls')
    return [outputs[a]['s'] for a in routes.ARMS], len(repeats), sum(bool(v) for v in same['aliases'].values())


def inspect_job(key, job, stamp, inventory, authorization):
    elected = load(fleet.DONE / key)
    attempt = Path(elected['attempt'])
    marker = attempt / 'done.json'
    done = load(marker)
    task = load(attempt / 'task.json')
    samples = plan.check_job(job, key, stamp)
    require(attempt.parent == Path(job['folder']) / 'jobs' / key[:-5]
            and task['attempt'] == str(attempt) and task['key'] == done['key'] == key
            and elected['job'] == task['job'] == job and elected['sha256'] == hashfile(marker)
            and elected['fingerprint'] == task['fingerprint'] == done['fingerprint'] == digest(job)
            and done['phase'] == job['phase'] and done['run'] == job['run'] and done['experiment'] == stamp
            and done['dataset'] == job['dataset'] and done['category'] == job['category']
            and done['keys'] == job['keyset'] and done['bank'] == job['reference']['bank']
            and done['physical'] == task['physical'] and done['uuid'] == task['uuid']
            and done['images'] == len(done['rows']) == len(samples)
            and elected['created'] <= done['start'] < done['end'], 'SITE job receipt mismatch')

    records = []
    for offset, (rec, sample) in enumerate(zip(done['rows'], samples, strict=True)):
        path = Path(rec['path'])
        row = read_row(rec)
        origin = load(path.parent / 'task.json')
        begin = load(path.parent / 'begin.json')
        slot = fleet.SLOTS / origin['slot']
        before = load(slot / 'before.json')
        require(path.resolve().parent.parent == attempt.parent and path.name == f'{offset:04d}.json.gz'
                and rec['id'] == sample['id'] and load(path.with_name(path.name + '.ok')) == rec
                and origin['key'] == key and origin['job'] == job and origin['attempt'] == str(path.parent)
                and origin['slot'] == begin['slot'] == slot.name and before['authorization'] == authorization
                and origin['physical'] == before['physical'] == row['physical']
                and row['uuid'] == origin['uuid'] == begin['state']['uuid']
                == inventory[str(origin['physical'])]['uuid']
                and origin['fingerprint'] == row['fingerprint'] == elected['fingerprint']
                and before['pid'] == begin['pid'] and begin['state']['pids'] == [begin['pid']]
                and begin['time'] <= row['start'] < row['end'] <= done['end'], 'SITE row or physical GPU provenance')
        held = job['start'] + offset if job['phase'] == 'normal' else None
        records.append((rec, row, sample, held))
    return done, records


def score_table(ids, values, controls=None):
    require(len(ids) == len(set(ids)) == len(values) and set(ids) == values.keys(), 'SITE sample completeness')
    table = np.asarray([values[k] for k in ids], dtype=np.float64)
    require(table.shape == (len(ids), len(routes.ARMS)) and np.isfinite(table).all(), 'SITE score geometry')
    if controls is None:
        return table
    require(controls.dtype == np.float64 and controls.shape == (len(ids), len(ALL))
            and np.isfinite(controls).all(), 'original score geometry')
    return np.column_stack((controls, table))


def calibration(folder, ds, query, table, verify):
    cuts = calibrate(ds, query, table, arm_ids=plan.SCORED)
    controls = read_calibration(run_dir(plan.original('cal', ds)) / 'cuts.json')
    require(tuple(controls.arm_ids) == ALL
            and all(cuts.cuts[cat][a] == value for cat, row in controls.cuts.items() for a, value in row.items()),
            'original cutoff differs')
    path = folder / 'cuts.json'
    if not path.is_file() and not verify:
        write_calibration(path, cuts)
        path.chmod(0o400)
    require(read_calibration(path) == cuts and not path.stat().st_mode & 0o222,
            'unsigned or changed SITE calibration')
    return dict(cuts_sha256=hashfile(path), thresholds=len(cuts.rows), calibration_sha256=cuts.digest)


def audit(phase, ds, verify=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU acceptance only')
    stamp = plan.check()
    folder = run_dir(plan.tag(phase, ds))
    scope = load(folder / 'config.json')
    jobs = load(folder / 'jobs.json')
    gates = plan.gates(phase, ds, stamp)
    require(jobs == plan.tasks(phase, ds, stamp, folder, gates), 'different SITE job list')
    inventory = load(fleet.F / 'inventory.json')
    base = plan.original_stamp()
    parents = Parents(base, Archive(validate=True))
    rows = plan.identities(phase, ds)
    q, ids = [s for s, _ in rows], [plan.reference_key(s, held) for s, held in rows]
    if phase == 'normal':
        controls, control_values, columns = None, {}, routes.ARMS
    else:
        query, controls = original_scores(plan.original(phase, ds), base)
        require(query == q, 'original query order differs')
        control_values, columns = dict(zip(ids, controls, strict=True)), plan.SCORED

    index, values = {}, {}
    repeats = same = 0
    start, end = float('inf'), 0.
    peak = reserved = 0
    for j, (key, job) in enumerate(jobs.items(), 1):
        done, records = inspect_job(key, job, stamp, inventory, scope['authorization'])
        start, end = min(start, done['start']), max(end, done['end'])
        peak, reserved = max(peak, done['peak_allocated']), max(reserved, done['peak_reserved'])
        for rec, row, sample, held in records:
            sid = plan.reference_key(sample, held)
            expected = parents.get(sample, phase, held)
            require(sid not in index, 'SITE identity counted twice')
            if held is None:
                np.testing.assert_array_equal(expected['original_values'], control_values[sid])
            values[sid], extra, aliases = validate_payload(row, sample, held, job, expected)
            repeats += extra
            same += aliases
            index[sid] = rec
        if j % 20 == 0:
            print('verified SITE', phase, ds, j, len(jobs), len(index), flush=True)
    observed = len(index)
    require(observed == sum(job['stop'] - job['start'] for job in jobs.values())
            and repeats == {'smoke': 2, 'normal': 28}.get(phase, 0) * len(routes.ARMS), 'SITE forward counts')
    if phase == 'dev':
        smoke_index = load_index('smoke', ds, stamp)
        smoke_q, smoke_x = load_scores('smoke', ds, stamp)
        require(len(smoke_index) == 16 and smoke_index.keys().isdisjoint(index), 'smoke counted twice')
        index.update(smoke_index)
        for sample, scores in zip(smoke_q, smoke_x, strict=True):
            sid = sample['id']
            np.testing.assert_array_equal(scores[:len(ALL)], control_values[sid])
            values[sid] = scores[len(ALL):]
    require(set(index) == set(ids) and len(index) == len(ids), 'incomplete raw index')
    matrix = score_table(ids, values, controls)
    mark = folder / 'accepted.json'
    if verify:
        require(mark.is_file() and (folder / 'index.json').is_file(), 'SITE acceptance required')
    signature = dict(calibration(folder, ds, q, matrix, verify)) if phase == 'cal' else {}
    if phase == 'test':
        path = run_dir(plan.tag('cal', ds)) / 'cuts.json'
        signature['cuts_sha256'] = gates[str(path)]
    require(stamp == plan.check() and gates == plan.gates(phase, ds, stamp), 'SITE changed during acceptance')
    record = dict(experiment=stamp, run=folder.name, phase=phase, dataset=ds, images=len(ids),
                  arms=list(columns), order=keyset(q), jobs=len(jobs), images_new=observed,
                  scored_new=observed * len(routes.ARMS), extra_forwards=repeats,
                  equivalent_new_arms=same, start=start, end=end, peak_allocated=peak, peak_reserved=reserved,
                  parents=gates, jobs_sha256=hashfile(folder / 'jobs.json'),
                  index_sha256=immutable(folder / 'index.json', index),
                  scores_sha256=array_file(folder / 'scores.npy', matrix, verify),
                  sealed=load(mark)['sealed'] if mark.is_file() else time.time(), **signature)
    immutable(mark, record)
    load_scores(phase, ds, stamp)
    load_index(phase, ds, stamp)
    print('accepted SITE', phase, ds, observed, len(ids), repeats, hashfile(mark), flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase')
    parser.add_argument('dataset')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    with (ROOT / 'producer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit(args.phase, args.dataset, args.verify)
