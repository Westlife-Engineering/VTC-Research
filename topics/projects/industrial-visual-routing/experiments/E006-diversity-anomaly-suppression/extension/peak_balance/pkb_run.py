"""Seal, scan and verify P57 using the authenticated P47 native CPU tile format."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import multiprocessing as mp
import os
import sys
import time

import pkb_grid as u
import pkb_probe as witness
from authority import END
from pkb_grid import (DS, FIELDS, HERE, LINES, LOCK, OUT, R, RISK, ROOT, SPLITS, TAG, WIDTH, bind,
                      checked_csv, digest, hashfile, load, require, run_dir, s)

# P26c also has a pr_run.py and is imported by the historical stack.
_policy_spec = spec_from_file_location('_pkb_policy_scan', u.EXT / 'policy_range/pr_run.py')
policy_scan = module_from_spec(_policy_spec)
sys.modules[_policy_spec.name] = policy_scan
_policy_spec.loader.exec_module(policy_scan)

prior = u.p47
FILES = tuple(dict.fromkeys((
    'PLAN.md', 'SCAN.md', 'pkb_grid.py', 'pkb_probe.py', 'pkb_run.py', 'test_pkb.py',
    '../operations/context.py', '../operations/control.py', '../authority.py', '../current.json',
    *(f'../dual_scale/{name}' for name in prior.FILES),
    *(f'../tail_width/{name}' for name in u.p50.FILES),
    *(f'../policy_range/{name}' for name in policy_scan.FILES),
)))


def source_tags():
    return (u.weighted.TAG, u.base.TAG, u.tails.TAG, u.policy.TAG)


def definition():
    parents = {}
    for tag in source_tags():
        base = run_dir(tag)
        accepted = load(base / 'accepted.json')
        inputs = load(base / 'inputs.json')
        marks = {name: hashfile(base / (name + '.json')) for name in ('accepted', 'inputs', 'config')}
        require(accepted['run'] == inputs['run'] == base.name and accepted['inputs'] == marks['inputs']
                and inputs['config'] == marks['config'], f'P57 historical input and config {tag}')
        parents[tag] = dict(run=base.name, **marks)
    return dict(authorization=u.AUTH, archived=u.verify_archive(),
                code={key: hashfile(HERE / key) for key in FILES}, parents=parents,
                kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))), normal=u.study.check(),
                historical_stamps={'P39': u.weighted.check(), 'P47': prior.check(),
                                   'P50': u.p50.check(), 'P56': policy_scan.check()},
                actions=u.labels(), endpoints=list(u.ENDPOINTS), masks=u.mask_labels(),
                risks=list(RISK), design={key: list(value) for key, value in u.DESIGN.items()},
                p39=u.P39, priors={key: list(value) for key, value in u.PRIORS.items()},
                p56_lines=list(u.P56_LINES), historical_lines=[list(pair) for pair in u.HISTORY_LINES],
                historical_masks=list(u.HISTORY_MASKS), states=u.TOTAL, control=list(u.REF),
                tables=list(FIELDS), counts=list(u.h.co.DESCRIPTION), rank=list(u.h.co.RANKS),
                precision='native FP64 risk, raw single answers and full paired-pressure readings')


def check():
    record = load(LOCK)
    require(record['stamp'] == digest(record['spec']) == digest(definition()), 'P57 sealed identity')
    return record['stamp']


def seal(verify):
    spec = definition()
    require(spec == definition(), 'stable P57 sources')
    s.rs.fixed(LOCK, dict(stamp=digest(spec), spec=spec), verify)
    print('P57 sealed', check(), flush=True)


def order():
    return list(range(len(RISK)))


_scope = dict(vars(prior), __name__=__name__, __file__=__file__, u=u, witness=witness, HERE=HERE,
              LOCK=LOCK, OUT=OUT, ROOT=ROOT, TAG=TAG, WIDTH=WIDTH, RISK=RISK, LINES=LINES, check=check,
              definition=definition, source_tags=source_tags, order=order, FILES=FILES)
_archive = dict(prior._archive, __name__=__name__, RISK=RISK, WIDTH=WIDTH, LINES=LINES)
for key in ('tasks', 'name', 'inspect', 'read'):
    globals()[key] = _archive[key] = _scope[key] = bind(getattr(prior, key), _archive)
for key in ('inputs_receipt', 'start_proof', 'tile_task'):
    globals()[key] = _scope[key] = bind(getattr(prior, key), _scope)
_open_grid = bind(prior.open_grid, _scope)


def started_hash(base, stamp):
    start_proof(base, stamp)
    record = load(base / 'started.json')
    config = load(base / 'config.json')
    require(config['created'] <= record['time'] < END, 'P57 actual start in authorized window')
    return hashfile(base / 'started.json')


def open_grid():
    base, receipt, axes = _open_grid()
    require(receipt['started'] == started_hash(base, receipt['stamp']), 'P57 launch evidence')
    return base, receipt, axes


def run(workers, verify):
    stamp = check()
    if verify or time.time() >= END:
        base = run_dir(TAG)
        started_hash(base, stamp)
        if verify:
            open_grid()
    else:
        base = u.allocate(TAG, [run_dir(key).name for key in source_tags()], stamp=stamp)
    began = time.monotonic()
    parents = u.histories()
    data = u.prepare(parents)
    s.rs.fixed(base / 'inputs.json', inputs_receipt(base, stamp, data, verify), verify)
    totals, tiles, receipts = Counter(), {}, {}
    _scope['CTX'] = data, parents, witness.cube_proofs(), base, stamp, verify
    print('P57 starting', base.name, workers, len(RISK), u.TOTAL, stamp, flush=True)
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for key, values, receipt, elapsed in pool.imap_unordered(tile_task, order()):
                require(key not in receipts, f'duplicate P57 tile {key}')
                totals.update(values)
                tiles[key], receipts[key] = values, receipt
                print('P57 tile', key, round(elapsed, 2), round(time.monotonic() - began, 2),
                      {field: totals[field] for field in ('states', 'raw', 'spare_iso_omit',
                                                         'drop_both', 'prior', 'bytes')}, flush=True)
    finally:
        _scope['CTX'] = None
    require(stamp == check() and set(receipts) == set(RISK) and totals['states'] == u.TOTAL
            and totals['prior'] == sum(witness.prior_count(key) for key in RISK)
            and totals['cube'] == 0, 'complete P57 coverage')
    summary = checked_csv(OUT / 'tiles.csv', [dict(key=key, **tiles[key]) for key in RISK], verify)
    s.rs.fixed(base / 'accepted.json', dict(run=base.name, stamp=stamp, inputs=hashfile(base / 'inputs.json'),
                                          started=started_hash(base, stamp), counts=dict(totals),
                                          receipts=receipts, summary=summary), verify)
    print('P57 accepted', verify, stamp, dict(totals), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', 'run', 'check'))
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= len(RISK), 'P57 CPU only')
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
