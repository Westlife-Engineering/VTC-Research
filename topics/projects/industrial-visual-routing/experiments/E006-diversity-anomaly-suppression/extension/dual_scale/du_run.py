"""Seal, run, resume, verify and read the P47 native threshold scan."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np

import du_grid as u
import du_probe as witness
from authority import END
from ua_grid import bind
from du_grid import (DS, FIELDS, HERE, LINES, LOCK, OUT, R, RISK, ROOT, SPLITS, TAG, WIDTH,
                     checked_csv, digest, hashfile, load, p, require, run_dir, s)

_previous = u.mixture.prior_scan
FILES = tuple(dict.fromkeys((
    'PLAN.md', 'SCAN.md', 'du_grid.py', 'du_probe.py', 'du_run.py', 'test_du.py',
    '../../verification/archived.py', '../../common6.py', '../../runtime.sh',
    '../operations/branch_grid.py', '../upper_action/ua_grid.py', '../upper_action/ua_probe.py',
    '../tail_mixture/tm_data.py', '../tail_mixture/tm_run.py', '../tail_mixture/tm_test.py',
    '../signal_range/sr_data.py', '../signal_range/sr_run.py',
    '../full_cube/fc_run.py', '../full_cube/fc_scan.py', '../full_cube/fc_inputs.py',
    *(key for key in _previous.FILES if key.startswith('../')),
)))
P40 = witness.P40
CTX = None


def source_tags():
    return tuple(dict.fromkeys((u.surface.TAG, u.weighted.TAG, u.g.TAG, u.g.cd.TAG, P40,
                               u.rd.hc.name(u.h.hf.SIGNALS[0]),
                               *(name for d in DS for name in u.h.hf.w.inputs(d)))))


def definition():
    archived = u.verify_archive()
    return dict(authorization=u.AUTH, archived=archived, code={key: hashfile(HERE / key) for key in FILES},
                parents={key: hashfile(run_dir(key) / 'accepted.json') for key in source_tags()},
                kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),
                historical_stamps={'P34': u.surface.check(), 'P39': u.weighted.check(),
                                   'P40': load(R / 'extension/full_cube/protocol.json')['stamp']},
                actions=u.labels(), endpoints=list(u.ENDPOINTS), risks=list(RISK), masks=u.mask_labels(),
                control=list(u.REF), tables=list(FIELDS), counts=list(u.h.co.DESCRIPTION),
                rank=list(u.h.co.RANKS), historical_lines=[list(pair) for pair in u.HISTORY_LINES],
                p40_probes=[list(probe) for probe in witness.CUBE_CASES], states=u.TOTAL,
                precision='uint32 change offsets, uint16 conditions, uint64 decisions, FP64 readouts')


def check():
    record = load(LOCK)
    require(record['stamp'] == digest(record['spec']) == digest(definition()), 'P47 sealed identity')
    return record['stamp']


def seal(verify):
    spec = definition()
    u.histories()
    require(spec == definition(), 'stable P47 sources')
    s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), verify)
    print('sealed', check(), flush=True)


def order():
    return list(range(len(RISK)))


# P39's one-risk tile format also supplies archive inspection and checked reads.
_archive = dict(vars(_previous), __name__=__name__, WIDTH=WIDTH, LINES=LINES, RISK=RISK,
                FIELDS=FIELDS, t=SimpleNamespace(parent=u.surface))
for _key in ('tasks', 'name', 'inspect', 'read'):
    _archive[_key] = bind(getattr(_previous, _key), _archive)
tasks = _archive['tasks']
name = _archive['name']
inspect = _archive['inspect']
read = _archive['read']


def inputs_receipt(base, stamp, data, verify):
    endpoints = [dict(index=i, arm=arm, position=role) for i, (role, arm) in
                 enumerate((role, arm) for role, arms in
                           (('L', u.LOWER), ('U', u.UPPER), ('B', u.BACKGROUNDS)) for arm in arms)]
    arrays = u.axis_arrays(data)
    return dict(run=base.name, stamp=stamp, config=hashfile(base / 'config.json'),
                datasets=data.bank.datasets, order=order(),
                risk=checked_csv(OUT / 'signals.csv', u.profile(data), verify),
                directions=checked_csv(OUT / 'directions.csv', u.labels(), verify),
                masks=checked_csv(OUT / 'masks.csv', u.mask_labels(), verify),
                endpoints=checked_csv(OUT / 'endpoints.csv', endpoints, verify),
                axes={k: s.rs.stable_array(base / (k + '.npy'), values, verify) for k, values in arrays.items()})


def open_grid():
    base = run_dir(TAG)
    receipt = load(base / 'accepted.json')
    inputs = load(base / 'inputs.json')
    require(receipt['stamp'] == check() == inputs['stamp']
            and receipt['run'] == inputs['run'] == base.name
            and inputs['config'] == hashfile(base / 'config.json')
            and receipt['inputs'] == hashfile(base / 'inputs.json')
            and inputs['order'] == order() and set(receipt['receipts']) == set(RISK),
            'P47 accepted identity')
    require(receipt['counts']['states'] == u.TOTAL
            and receipt['counts']['prior'] == sum(witness.prior_count(k) for k in RISK)
            and receipt['counts']['cube'] == sum(witness.cube_count(k) for k in RISK),
            'P47 output coverage')
    for record, filename in (('risk', 'signals'), ('directions', 'directions'),
                             ('masks', 'masks'), ('endpoints', 'endpoints')):
        require(inputs[record]['sha256'] == hashfile(OUT / (filename + '.csv')), f'P47 {record} table')
    require(receipt['summary']['sha256'] == hashfile(OUT / 'tiles.csv'), 'P47 summary table')
    arrays = {}
    expected = {f'{key}-{ph}-{d}' for ph, d in SPLITS for key in ('risk', 'CP31', 'CP30', 'masks')}
    require(set(inputs['axes']) == expected, 'P47 input axis inventory')
    for key, fp in inputs['axes'].items():
        path = base / (key + '.npy')
        require(fp == hashfile(path), f'P47 input axis {key}')
        arrays[key] = np.load(path, mmap_mode='r', allow_pickle=False)
    axes = {key: values for key, values in arrays.items() if not key.startswith('risk-')}
    for ph, d in SPLITS:
        suffix = f'{ph}-{d}'
        block = arrays[f'risk-{suffix}']
        cp31, cp30 = (axes[f'{code}-{suffix}'] for code in ('CP31', 'CP30'))
        actual = axes[f'masks-{suffix}']
        require(block.ndim == 2 and block.shape == (len(RISK), len(cp31))
                and block.dtype == np.float64 and actual.dtype == np.bool_
                and np.array_equal(actual, u.masks(cp31, cp30)), f'P47 feature layout {suffix}')
        for j, risk in enumerate(RISK):
            axes[f'{risk}-{suffix}'] = block[j]
    for risk in RISK:
        values = [axes[f'{risk}-{ph}-{d}'] for ph, d in SPLITS]
        axes[risk] = np.unique(np.r_[np.concatenate(values), np.inf])
        require(len(axes[risk]) == u.STATE_COUNT and np.isposinf(axes[risk][-1])
                and np.isfinite(axes[risk][:-1]).all(), f'P47 complete risk axis {risk}')
    axes['masks'] = np.arange(WIDTH, dtype=np.uint16)
    return base, receipt, axes


def start_proof(base, stamp, key=None):
    marker = base / 'started.json'
    if key is not None:
        with (base / 'started.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                now = time.time()
                require(now < END, 'P47 launch window')
                s.rs.fixed(marker, dict(stamp=stamp, first=key, time=now), False)
    entered = load(marker)
    require(entered['stamp'] == stamp and entered['time'] < END and entered['first'] in RISK,
            'P47 initial execution receipt')


def tile_task(j):
    data, prior, cube, base, stamp, verify = CTX
    started, cpu = time.time(), time.process_time()
    key = RISK[j]
    directory = base / 'signals' / key
    path, receipt = directory / 'cells.npz', directory / 'accepted.json'
    if receipt.is_file() and not verify:
        old = load(receipt)
        require(old['stamp'] == stamp and old['key'] == key and old['archive'] == hashfile(path)
                and old['statistics']['prior'] == witness.prior_count(key)
                and old['statistics']['cube'] == witness.cube_count(key), f'intact P47 resume tile {key}')
        return key, old['statistics'], hashfile(receipt), 0.
    require(shutil.disk_usage(R).free > 10 * 2**30, 'E006 free disk floor')
    if not verify:
        start_proof(base, stamp, key)
    guard = witness.Witness(prior, cube)
    row, axis, calls = u.tile(data, j, guard)
    require(guard.matches == witness.prior_count(key) and guard.cube_matches == witness.cube_count(key)
            and len(axis) == u.STATE_COUNT, f'P47 prior coverage {key}')
    stats = inspect(row, len(axis))
    archive = p.compress(path, dict(**row, shared=axis), verify)
    stats.update(prior=guard.matches, cube=guard.cube_matches, bytes=path.stat().st_size)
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
    cube = witness.cube_proofs()
    s.rs.fixed(base / 'inputs.json', inputs_receipt(base, stamp, data, verify), verify)
    totals, tiles, receipts = Counter(), {}, {}
    CTX = data, prior, cube, base, stamp, verify
    print('P47 starting', base.name, workers, len(RISK), u.TOTAL, stamp, flush=True)
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for key, values, receipt, elapsed in pool.imap_unordered(tile_task, order()):
                require(key not in receipts, f'duplicate P47 tile {key}')
                totals.update(values)
                tiles[key], receipts[key] = values, receipt
                print('P47 tile', key, round(elapsed, 2), round(time.monotonic() - began, 2),
                      {field: totals[field] for field in ('states', 'raw', 'spare_iso_omit',
                                                          'drop_both', 'prior', 'cube', 'bytes')}, flush=True)
    finally:
        CTX = None
    require(stamp == check() and set(receipts) == set(RISK) and totals['states'] == u.TOTAL
            and totals['prior'] == sum(witness.prior_count(key) for key in RISK)
            and totals['cube'] == sum(witness.cube_count(key) for key in RISK), 'complete P47 coverage')
    summary = checked_csv(OUT / 'tiles.csv', [dict(key=key, **tiles[key]) for key in RISK], verify)
    s.rs.fixed(base / 'accepted.json', dict(run=base.name, stamp=stamp, inputs=hashfile(base / 'inputs.json'),
                                          counts=dict(totals), receipts=receipts, summary=summary), verify)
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
