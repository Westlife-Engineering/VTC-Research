"""Seal, run, verify and read the P45 native threshold scan."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
import os
import shutil
import time
from types import SimpleNamespace

import ua_grid as u
import ua_probe as witness
from authority import END
from ua_grid import (CP, DS, FIELDS, HERE, LEVELS, LINES, LOCK, OUT, R, RISK, ROOT,
                     SPLITS, TAG, WIDTH, checked_csv, digest, hashfile, load, p, require,
                     run_dir, s)

_prior = u.mixture.prior_scan
_sources = (
    'SCAN.md', 'test_ua.py', 'ua_grid.py', 'ua_probe.py', 'ua_run.py', '../design.py',
    '../host_frontier/hf_inputs.py', '../host_frontier/hf_core.py', '../host_frontier/hf_omit.py',
    '../gate_limits/rebuild.py', '../gate_precision/precision.py',
    '../full_cube/fc_inputs.py', '../full_cube/fc_scan.py', '../full_cube/fc_run.py',
    '../tail_mixture/tm_data.py', '../tail_mixture/tm_run.py',
    '../signal_range/sr_data.py', '../signal_range/sr_run.py',
    *(k for k in _prior.FILES if k.startswith('../')),
)
FILES = tuple(dict.fromkeys(_sources))
P40 = 'all-action-cube'
CTX = None


def source_tags():
    """Receipts for the accepted risk, decision and original score inputs."""
    return tuple(dict.fromkeys((u.surface.TAG, u.weighted.TAG, u.g.TAG, P40,
                               u.rd.hc.name(u.hf.SIGNALS[0]),
                               *(name for d in DS for name in u.hf.w.inputs(d)))))


def definition():
    upper = [u.BY_FACTOR[key] for key in (*u.FACTORIAL, *u.EXTRA)]
    return dict(authorization=u.AUTH, code={k: hashfile(HERE / k) for k in FILES},
                sources={k: hashfile(run_dir(k) / 'accepted.json') for k in source_tags()},
                kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),
                historical_stamps={
                    'P34': u.surface.check(), 'P39': u.weighted.check(),
                    'P40': load(u.R / 'extension/full_cube/protocol.json')['stamp'],
                },
                upper=upper, actions=u.labels(), risks=list(RISK), levels=list(LEVELS),
                control=list(u.REF), tables=list(FIELDS), counts=list(u.h.co.DESCRIPTION),
                rank=list(u.h.co.RANKS), cube=[list(k) for k in witness.CUBE_CASES],
                cube_action=list(witness.CUBE_ACTION), states=u.TOTAL,
                precision='uint32 runs, uint64 decisions, FP64 ranks and omissions')


def check():
    old = load(LOCK)
    require(old['stamp'] == digest(old['spec']) == digest(definition()), 'P45 sealed identity')
    return old['stamp']


def seal(verify=False):
    spec = definition()
    u.prepare(u.histories())
    require(spec == definition(), 'stable P45 sources')
    s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), verify)
    print('sealed', check(), flush=True)


def order():
    return list(range(len(RISK)))


# P37/P39's accepted one-risk archive layout, bound to P45 coordinates.
_archive = dict(vars(_prior), __name__=__name__, ROOT=ROOT, R=R, HERE=HERE, OUT=OUT, LOCK=LOCK,
                TAG=TAG, RISK=RISK, LEVELS=LEVELS, WIDTH=WIDTH, LINES=LINES, FIELDS=FIELDS,
                check=check, order=order, t=SimpleNamespace(parent=u.surface))
for _key in ('tasks', 'name', 'inspect', 'rel', 'open_grid', 'read'):
    _archive[_key] = u.bind(getattr(_prior, _key), _archive)
tasks = _archive['tasks']
name = _archive['name']
inspect = _archive['inspect']
rel = _archive['rel']
read = _archive['read']


def open_grid():
    base, receipt, axes = grid = _archive['open_grid']()
    inputs = load(base / 'inputs.json')
    require(receipt['counts']['states'] == u.TOTAL and all(len(axes[k]) == u.STATE_COUNT for k in RISK)
            and receipt['counts']['prior'] == len(RISK) * witness.OVERLAP
            and receipt['counts']['cube'] == len(witness.CUBE_CASES)
            and receipt['summary']['sha256'] == hashfile(OUT / 'tiles.csv')
            and inputs['directions']['sha256'] == hashfile(OUT / 'directions.csv')
            and inputs['risk']['sha256'] == hashfile(OUT / 'signals.csv'), 'P45 output coverage')
    return grid


def tile_task(j):
    data, prior, cube, base, stamp, verify = CTX
    start, cpu = time.time(), time.process_time()
    key = RISK[j]
    directory = base / 'signals' / key
    path, receipt = directory / 'cells.npz', directory / 'accepted.json'
    if receipt.is_file() and not verify:
        old = load(receipt)
        require(old['stamp'] == stamp and old['key'] == key and old['archive'] == hashfile(path),
                f'intact P45 resume tile {key}')
        return key, old['statistics'], hashfile(receipt), 0.
    require(shutil.disk_usage(R).free > 10 * 2**30, 'E006 free disk floor')
    if not verify:
        # The first clocked tile is the evidence that this registered scan started in-window.
        marker = base / 'started.json'
        with (base / 'started.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                require(start < END, 'P45 launch window')
                s.rs.fixed(marker, dict(stamp=stamp, first=key, time=start), False)
            else:
                entered = load(marker)
                require(entered['stamp'] == stamp and entered['time'] < END
                        and entered['first'] in RISK, 'P45 initial execution receipt')
    guard = witness.Witness(prior, cube)
    row, axis, calls = u.tile(data, j, guard)
    expected_cube = sum(risk == key for risk, _, _ in witness.CUBE_CASES)
    require(guard.matches == witness.OVERLAP and guard.cube_matches == expected_cube
            and len(axis) == u.STATE_COUNT, f'P45 prior coverage {key}')
    stats = inspect(row, len(axis))
    archive = p.compress(path, dict(**row, shared=axis), verify)
    stats.update(prior=guard.matches, cube=guard.cube_matches, bytes=path.stat().st_size)
    usage = (load(receipt)['usage'] if verify
             else dict(start=start, end=time.time(), cpu=time.process_time() - cpu))
    s.rs.fixed(receipt, dict(stamp=stamp, key=key, statistics=stats, archive=archive,
                             calls=calls, usage=usage), verify)
    return key, stats, hashfile(receipt), time.time() - start


def run(workers, verify=False):
    global CTX
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= workers <= len(RISK),
            'CPU only, one worker per risk at most')
    stamp = check()
    if verify or time.time() >= END:
        base = run_dir(TAG)
        entered = load(base / 'started.json')
        require(entered['stamp'] == stamp and entered['time'] < END
                and entered['first'] in RISK, 'P45 requires an in-window start')
        if verify:
            open_grid()
    else:
        # The registration records every accepted scientific input and fixes the scope.
        base = u.allocate(TAG, [run_dir(k).name for k in source_tags()], stamp=stamp)
    start = time.monotonic()
    prior = u.histories()
    blocks = u.prepare(prior)
    rows = u.profile(blocks)
    data = u.inputs(blocks, prior)
    cube = witness.cube_proofs()
    original = prior[0][0]
    inputs = dict(run=base.name, stamp=stamp, config=hashfile(base / 'config.json'),
                  datasets=load(original / 'inputs.json')['datasets'],
                  risk=checked_csv(OUT / 'signals.csv', rows, verify),
                  axes={rel(k): s.rs.stable_array(base / (rel(k) + '.npy'), blocks[k], verify)
                        for k in SPLITS},
                  cp=hashfile(original / 'axes.npz'),
                  directions=checked_csv(OUT / 'directions.csv', u.labels(), verify), order=order())
    s.rs.fixed(base / 'inputs.json', inputs, verify)
    totals, tiles, receipts = Counter(), {}, {}
    CTX = data, prior, cube, base, stamp, verify
    print('P45 starting', base.name, workers, len(RISK), u.TOTAL, stamp, flush=True)
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for key, values, receipt, elapsed in pool.imap_unordered(tile_task, order()):
                require(key not in receipts, f'duplicate P45 tile {key}')
                totals.update(values)
                tiles[key], receipts[key] = values, receipt
                print('P45 tile', key, round(elapsed, 2), round(time.monotonic() - start, 2),
                      {k: totals[k] for k in ('states', 'raw', 'spare_iso_omit', 'drop_both',
                                              'prior', 'cube', 'bytes')}, flush=True)
    finally:
        CTX = None
    require(stamp == check() and set(receipts) == set(RISK) and totals['states'] == u.TOTAL
            and totals['prior'] == len(RISK) * witness.OVERLAP
            and totals['cube'] == len(witness.CUBE_CASES), 'complete P45 coverage')
    summary = checked_csv(OUT / 'tiles.csv', [dict(key=k, **tiles[k]) for k in RISK], verify)
    s.rs.fixed(base / 'accepted.json', dict(run=base.name, stamp=stamp,
               inputs=hashfile(base / 'inputs.json'), counts=dict(totals), receipts=receipts,
               summary=summary), verify)
    print('accepted', verify, stamp, dict(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'run', 'check'))
    parser.add_argument('--workers', type=int, default=len(RISK))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= len(RISK), 'CPU only')
    if args.action == 'check':
        print(check())
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'scan.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'seal':
                seal(args.verify)
            else:
                run(args.workers, args.verify)
