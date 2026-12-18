"""Seal, run, resume, verify and read the P49 native threshold scan."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time

import numpy as np

import lc_grid as u
import lc_probe as probe
from authority import END
from lc_grid import (DS, FIELDS, HERE, LINES, LOCK, OUT, R, RISK, ROOT, SPLITS, TAG, WIDTH,
                     checked_csv, digest, hashfile, load, require, run_dir, s)

FILES = tuple(dict.fromkeys((
    'PLAN.md', 'SCAN.md', 'lc_grid.py', 'lc_probe.py', 'lc_run.py', 'test_lc.py',
    '../../verification/archived.py', '../../common6.py', '../../runtime.sh',
    '../dual_scale/PLAN.md', '../dual_scale/du_grid.py', '../fixed_static/PLAN.md',
    '../operations/branch_grid.py', '../upper_action/PLAN.md',
    *(f'../upper_action/{key}' for key in u.upper_scan.FILES if not key.startswith('../')),
    *(key for key in u.upper_scan.FILES if key.startswith('../')),
)))
CTX = None


def source_tags():
    return tuple(dict.fromkeys((*u.upper_scan.source_tags(), u.upper.TAG, u.upper.g.cd.TAG)))


def definition():
    return dict(authorization=u.AUTH, archived=u.verify_archive(),
                code={key: hashfile(HERE / key) for key in FILES},
                parents={key: hashfile(run_dir(key) / 'accepted.json') for key in source_tags()},
                kernel=hashfile(u.upper.h.sk._library_path(hashfile(u.upper.h.sk.SOURCE))),
                historical_stamps={'P45': u.upper_scan.check()},
                low_factors=[u.BY_FACTOR[key] for key in (*u.FACTORIAL, *u.EXTRA)],
                actions=u.labels(), endpoints=list(u.ENDPOINTS), risks=list(RISK), masks=u.mask_labels(),
                control=list(u.REF), static=list(u.STATIC), tables=list(FIELDS),
                counts=list(u.upper.h.co.DESCRIPTION), rank=list(u.upper.h.co.RANKS),
                historical_lines=[list(pair) for pair in u.HISTORY_LINES],
                deployable_states=u.DEPLOYABLE_TOTAL, diagnostic_states=u.DIAGNOSTIC_TOTAL, states=u.TOTAL,
                precision='uint32 change offsets, uint16 conditions, uint64 decisions, FP64 readouts')


def check():
    record = load(LOCK)
    require(record['stamp'] == digest(record['spec']) == digest(definition()), 'P49 sealed identity')
    return record['stamp']


def seal(verify):
    spec = definition()
    u.prepare(u.histories())
    require(spec == definition(), 'stable P49 sources')
    s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), verify)
    print('sealed', check(), flush=True)


def order():
    return list(range(len(RISK)))


# P45 and P49 share the layout of the accepted P39 one-risk tile.
_archive = dict(u.upper_scan._archive, __name__=__name__, WIDTH=WIDTH, LINES=LINES, RISK=RISK,
                FIELDS=FIELDS)
for _name in ('tasks', 'name', 'inspect', 'read'):
    _archive[_name] = u.upper.bind(_archive[_name], _archive)
tasks = _archive['tasks']
name = _archive['name']
read = _archive['read']


def inspect(row, states):
    stats = _archive['inspect'](row, states)
    split = len(u.DEPLOYABLE_LINES)
    for kind, group in (('deployable', row['counts'][:, :split]), ('diagnostic', row['counts'][:, split:])):
        counts = group.sum(axis=(0, 1), dtype=np.int64)
        stats[f'{kind}_states'] = states * WIDTH * group.shape[1]
        stats.update({f'{kind}_{field}': int(value) for field, value in zip(FIELDS, counts, strict=True)})
    require(all(stats[key] == stats[f'deployable_{key}'] + stats[f'diagnostic_{key}']
                for key in ('states', *FIELDS)), 'P49 separate scan counts')
    return stats


def endpoint_labels():
    return [dict(index=i, arm=arm, score_cal=u.score_arm(arm, 'cal'), score_test=u.score_arm(arm, 'test'))
            for i, arm in enumerate(u.ENDPOINTS)]


def inputs_receipt(base, stamp, data, verify):
    arrays = u.axis_arrays(data)
    return dict(run=base.name, stamp=stamp, config=hashfile(base / 'config.json'),
                datasets=data.datasets, order=order(),
                risk=checked_csv(OUT / 'signals.csv', u.profile(data), verify),
                directions=checked_csv(OUT / 'directions.csv', u.labels(), verify),
                masks=checked_csv(OUT / 'masks.csv', u.mask_labels(), verify),
                endpoints=checked_csv(OUT / 'endpoints.csv', endpoint_labels(), verify),
                axes={k: s.rs.stable_array(base / (k + '.npy'), values, verify) for k, values in arrays.items()})


def start_proof(base, stamp, key=None):
    marker = base / 'started.json'
    if key is not None:
        with (base / 'started.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                now = time.time()
                require(now < END, 'P49 launch window')
                s.rs.fixed(marker, dict(stamp=stamp, first=key, time=now), False)
    record = load(marker)
    require(record['stamp'] == stamp and record['time'] < END and record['first'] in RISK,
            'P49 initial execution receipt')
    return hashfile(marker)


def verify_totals(totals):
    require(totals['states'] == u.TOTAL and totals['deployable_states'] == u.DEPLOYABLE_TOTAL
            and totals['diagnostic_states'] == u.DIAGNOSTIC_TOTAL
            and totals['prior'] == sum(probe.prior_count(key) for key in RISK)
            and all(totals[key] == totals['deployable_' + key] + totals['diagnostic_' + key]
                    for key in FIELDS), 'P49 complete and separately classified output coverage')


def open_grid():
    base = run_dir(TAG)
    receipt = load(base / 'accepted.json')
    inputs = load(base / 'inputs.json')
    require(receipt['stamp'] == check() == inputs['stamp']
            and receipt['run'] == inputs['run'] == base.name
            and inputs['config'] == hashfile(base / 'config.json')
            and receipt['inputs'] == hashfile(base / 'inputs.json')
            and receipt['started'] == start_proof(base, receipt['stamp'])
            and inputs['order'] == order() and set(receipt['receipts']) == set(RISK), 'P49 accepted identity')
    verify_totals(receipt['counts'])
    for section, filename in (('risk', 'signals'), ('directions', 'directions'),
                              ('masks', 'masks'), ('endpoints', 'endpoints')):
        require(inputs[section]['sha256'] == hashfile(OUT / (filename + '.csv')), f'P49 {section} table')
    require(receipt['summary']['sha256'] == hashfile(OUT / 'tiles.csv'), 'P49 summary table')
    arrays = {}
    expected = {f'{key}-{phase}-{d}' for phase, d in SPLITS for key in ('risk', u.CP, 'masks')}
    require(set(inputs['axes']) == expected, 'P49 input axis inventory')
    for key, checksum in inputs['axes'].items():
        path = base / (key + '.npy')
        require(checksum == hashfile(path), f'P49 input axis {key}')
        arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
    axes = {key: values for key, values in arrays.items() if not key.startswith('risk-')}
    for phase, d in SPLITS:
        suffix = f'{phase}-{d}'
        block = arrays[f'risk-{suffix}']
        cp, mask = axes[f'{u.CP}-{suffix}'], axes[f'masks-{suffix}']
        require(block.shape == (len(RISK), len(cp)) and block.dtype == np.float64
                and np.isfinite(block).all() and mask.dtype == np.bool_
                and np.array_equal(mask, u.masks(cp)), f'P49 feature layout {suffix}')
        for j, risk in enumerate(RISK):
            axes[f'{risk}-{suffix}'] = block[j]
    for risk in RISK:
        values = [axes[f'{risk}-{phase}-{d}'] for phase, d in SPLITS]
        axis = axes[risk] = np.unique(np.r_[np.concatenate(values), np.inf])
        require(len(axis) == u.STATE_COUNT and np.isposinf(axis[-1])
                and np.isfinite(axis[:-1]).all(), f'P49 complete risk axis {risk}')
    axes[u.CP] = np.asarray(u.LEVELS, dtype=np.float64)
    axes['masks'] = np.arange(WIDTH, dtype=np.uint16)
    return base, receipt, axes


def tile_task(j):
    data, prior, base, stamp, verify = CTX
    started, cpu = time.time(), time.process_time()
    key = RISK[j]
    directory = base / 'signals' / key
    path, receipt = directory / 'cells.npz', directory / 'accepted.json'
    if receipt.is_file() and not verify:
        old = load(receipt)
        require(old['stamp'] == stamp and old['key'] == key and old['archive'] == hashfile(path)
                and old['statistics']['prior'] == probe.prior_count(key), f'intact P49 resume tile {key}')
        return key, old['statistics'], hashfile(receipt), 0.
    require(shutil.disk_usage(R).free > 10 * 2**30, 'E006 free disk floor')
    if not verify:
        start_proof(base, stamp, key)
    guard = probe.Witness(prior)
    row, axis, calls = u.tile(data, j, guard)
    require(guard.matches == probe.prior_count(key) and len(axis) == u.STATE_COUNT,
            f'P49 prior coverage {key}')
    stats = inspect(row, len(axis))
    archive = u.upper.p.compress(path, dict(**row, shared=axis), verify)
    stats.update(prior=guard.matches, bytes=path.stat().st_size)
    usage = (load(receipt)['usage'] if verify else
             dict(start=started, end=time.time(), cpu=time.process_time() - cpu))
    s.rs.fixed(receipt, dict(stamp=stamp, key=key, statistics=stats, archive=archive,
                             calls=calls, usage=usage), verify)
    return key, stats, hashfile(receipt), time.time() - started


def run(workers, verify):
    global CTX
    stamp = check()
    if verify or time.time() >= END:
        base = run_dir(TAG)
        start_proof(base, stamp)
        if verify:
            open_grid()
    else:
        base = u.allocate(TAG, [run_dir(key).name for key in source_tags()], stamp=stamp)
    began = time.monotonic()
    prior = u.histories()
    data = u.prepare(prior)
    s.rs.fixed(base / 'inputs.json', inputs_receipt(base, stamp, data, verify), verify)
    totals, tiles, receipts = Counter(), {}, {}
    CTX = data, prior[-1], base, stamp, verify
    print('P49 starting', base.name, workers, len(RISK), u.TOTAL, stamp, flush=True)
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for key, values, receipt, elapsed in pool.imap_unordered(tile_task, order()):
                require(key not in receipts, f'duplicate P49 tile {key}')
                totals.update(values)
                tiles[key], receipts[key] = values, receipt
                print('P49 tile', key, round(elapsed, 2), round(time.monotonic() - began, 2),
                      {field: totals[field] for field in ('deployable_states', 'diagnostic_states',
                                                        'deployable_spare_iso_omit', 'diagnostic_spare_iso_omit',
                                                        'prior', 'bytes')}, flush=True)
    finally:
        CTX = None
    require(stamp == check() and set(receipts) == set(RISK), 'P49 stable sources and complete tiles')
    verify_totals(totals)
    summary = checked_csv(OUT / 'tiles.csv', [dict(key=key, **tiles[key]) for key in RISK], verify)
    s.rs.fixed(base / 'accepted.json', dict(run=base.name, stamp=stamp, inputs=hashfile(base / 'inputs.json'),
                                          started=start_proof(base, stamp), counts=dict(totals),
                                          receipts=receipts, summary=summary), verify)
    print('accepted', verify, stamp, dict(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'run', 'check'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= len(RISK),
            'CPU only, one worker per risk at most')
    if args.action == 'check':
        print(check(), flush=True)
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'scan.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'seal':
                seal(args.verify)
            else:
                run(args.workers, args.verify)
