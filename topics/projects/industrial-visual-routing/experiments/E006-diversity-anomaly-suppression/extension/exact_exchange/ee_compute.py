"""P21f exhaustive same-truth swaps against the frozen P21e risk assignment."""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import cache
import multiprocessing as mp
from pathlib import Path
import socket
import sys
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'stratum_swap')]
import ss_compute as ss
import ss_report as se
from authority import GUARD, SOURCE as AUTHORITY_SOURCE
from common6 import PLAN, keyset
from ss_compute import AUTH, END, R, allocate, digest, hashfile, load, require, run_dir, s, ts

TAG = 'exact-exchange-KSDD2'
ARCHIVE = R / 'extension/exact_exchange'
LOCK = ARCHIVE / 'protocol.json'
OUT = HERE / 'results'
LEVELS = tuple(str(k) for k in ts.LEVELS)
TRUTH = se.TRUTH
ARMS, INDEX, groups = ss.ARMS, ss.INDEX, ss.groups
FOCUS_IMAGES = (229, 245, 508, 911)
ENDPOINTS = ('L', 'U', 'W')
SOURCES = ('PLAN.md', 'ee_compute.py', 'ee_report.py', 'test_ee.py',
           '../stratum_swap/ss_compute.py', '../stratum_swap/ss_report.py',
           '../stratum_swap/ss_rank.py', '../two_sides/ts_compute.py',
           '../two_sides/ts_metrics.py', '../rank_match/position.py',
           '../authority.py', '../operations/control.py', '../operations/context.py',
           '../../runtime.sh')
GLOBALS = ('truth', 'y', 'singleton', 'bands', 'ranks', 'gate', 'ap192', 'assignment',
           'matching', 'condition_draws', 'condition_changes', 'index', 'prior', 'control')
PIECE = ('metrics', 'pairs', 'flags', 'conditional_flags')
CURRENT = None


@dataclass(frozen=True)
class Inputs:
    arrays: dict
    queries: list
    parent: object = None
    p21e: tuple = ()


def assignments(truth, gate, singleton, bands, score):
    """Order by truth, originally high image, then originally low image."""
    parts = [np.array([[-1, -1]], dtype=np.int32)]
    for label in range(len(TRUTH)):
        movable = (truth == label) & singleton
        high = np.flatnonzero(movable & gate)
        low = np.flatnonzero(movable & ~gate)
        parts.append(np.column_stack((np.repeat(high, len(low)), np.tile(low, len(high)))))
    index = np.concatenate(parts).astype(np.int32)
    hi, lo = index[1:].T
    in_band = (bands[:, hi] == bands[:, lo]).T
    exact = score[hi] == score[lo]
    require(np.array_equal(in_band[:, -1], exact) and np.all(in_band[:, 0])
            and np.all(~in_band[:, 1:] | in_band[:, :-1]), 'AP192 rank or exact tie drift')
    matching = np.vstack((np.ones((1, len(LEVELS)), dtype=bool), in_band))
    return index, matching


def masks(gate, index):
    """Recover each gate from its two actors, with [-1, -1] as the original assignment."""
    result = np.broadcast_to(gate, (len(index), len(gate))).copy()
    change = np.flatnonzero(index[:, 0] >= 0)
    result[change, index[change, 0]] = False
    result[change, index[change, 1]] = True
    return result


def conditional_draws(original, p21e, truth):
    """Use P21e's shared anomaly draws when the micro and normal assignments are fixed."""
    changed = p21e[:, ss.MOVES.index('positive')] != original
    by_class = np.stack([changed[..., truth == k].sum(-1) for k in range(len(TRUTH))], axis=-1)
    require(np.all(by_class[..., 0] == 0) and np.all(by_class % 2 == 0)
            and not by_class[:, 0].any(), 'P21e anomaly-only assignment')
    eligible = by_class[..., 1] == 0
    eligible[:, 0] = False
    keys = np.argwhere(eligible)
    counts = by_class[keys[:, 0], keys[:, 1], 2] // 2
    return keys.astype(np.int32), counts.astype(np.int16)


@cache
def install():
    return s.install()


def load_inputs():
    install()
    p = ts.Evidence(run_dir(ts.NAME), ts.check())
    root, receipt, old = se.open_run()
    require(receipt['parent'] == p.receipt['population'] == keyset(p.queries)
            and np.array_equal(old['index'], INDEX), 'P21d/P21e lineage')
    data = {k: old[k] for k in ('truth', 'y', 'singleton', 'bands', 'ranks', 'index',
                              'prior', 'control')}
    require(all(np.array_equal(data[k], getattr(p, k))
                for k in ('truth', 'y', 'singleton', 'bands', 'ranks'))
            and np.array_equal(data['prior'], p.stage[INDEX])
            and np.array_equal(data['control'], p.p22_joint[INDEX]), 'P21e array order')
    gate = p.gate[ss.RISK]
    score = p.scores[:, ts.STATIC.index('AP192')]
    rank, band = ts.rank.strata(score, data['truth'])
    require(np.array_equal(rank, data['ranks']) and np.array_equal(band, data['bands']),
            'fresh AP192 strata')
    require(np.all(old['masks'][:, :, 0] == gate)
            and np.array_equal(old['masks'][:, 2], p.masks[ss.RISK, list(ss.LEVELS)]),
            'original risk gate or P21e common draws')
    index, match = assignments(data['truth'], gate, data['singleton'], band, score)
    cond, changed = conditional_draws(gate, old['masks'], data['truth'])
    totals = np.bincount(data['truth'], minlength=3)
    high = np.bincount(data['truth'][gate], minlength=3)
    require((totals == [894, 8, 102]).all() and (high == [57, 2, 82]).all()
            and tuple(map(len, groups().values())) == (180, 150, 330, 1)
            and len(ARMS) == len(set(ARMS)) == 331 and len(index) == 49362
            and np.array_equal(np.bincount(cond[:, 0]), [147, 4095])
            and np.all(gate[list(FOCUS_IMAGES)] & data['singleton'][list(FOCUS_IMAGES)]
                       & (data['truth'][list(FOCUS_IMAGES)] == TRUTH.index('other'))),
            'P21e frozen design counts')
    data.update(gate=gate, ap192=score, assignment=index, matching=match,
                condition_draws=cond, condition_changes=changed)
    return Inputs(data, p.queries, p, (root, receipt))


def protocol():
    install()
    parent = {tag: hashfile(run_dir(tag) / 'accepted.json') for tag in (ts.NAME, ss.TAG)}
    return dict(schema=1, authorization=AUTH, parent=parent, p21d=ts.check()['stamp'],
                p21e=ss.check(), sources={k: hashfile(HERE / k) for k in SOURCES},
                arms=list(ARMS), source_indices=INDEX.tolist(), levels=list(LEVELS),
                truth=list(TRUTH), scope='same-truth high-low singleton exchange',
                assignments=49362, assignment_fields=['original_high', 'original_low'],
                focus_images=list(FOCUS_IMAGES), precisions=list(ss.MODES),
                methods=list(ENDPOINTS), regions=['high', 'low', 'all'],
                metrics=list(ss.METRICS), pair_regions=list(ss.REGIONS),
                conditions=list(se.NAMES), tolerance=ss.TOL, numpy=np.__version__,
                python=sys.version)


def check():
    record = load(LOCK)
    require(record['stamp'] == digest(record['spec']) == digest(protocol()), 'P21f protocol drift')
    return record


def contrasts(metrics, pairs):
    """Signed score margins with the P21e diagnostic order and shared native axes."""
    high = metrics[..., 1, 0, :] - metrics[..., 0, 0, :]
    low = metrics[..., 0, 1, :] - metrics[..., 1, 1, :]
    whole = metrics[..., 2:3, 2, :] - metrics[..., :2, 2, :]
    cross = pairs[..., 2:3, :] - pairs[..., :2, :]
    require(np.allclose(cross.sum(-1), whole[..., 1], atol=ss.TOL, rtol=0)
            and not np.any(cross[..., 0, 1]) and not np.any(cross[..., 1, 0]),
            'AUROC pair closure or static-side drift')
    return np.concatenate((high, low, whole[..., 0], whole[..., 1],
                           cross[..., 0, :], cross[..., 1, :]), axis=-1)


def evaluate(y, low, high, gate, index):
    mask = masks(gate, index)
    values = np.empty((len(mask), len(ss.MODES), len(ENDPOINTS), 3, len(ss.METRICS)))
    pairs = np.empty((len(mask), len(ss.MODES), len(ENDPOINTS), len(ss.REGIONS)))
    for h in range(len(ss.MODES)):
        values[:, h], pairs[:, h] = ss.kernel.evaluate(y, low[h], high[h], mask)
    require(np.isfinite(values).all() and np.isfinite(pairs).all()
            and np.allclose(pairs.sum(-1), values[..., 2, 1], atol=ss.TOL, rtol=0)
            and np.array_equal(values[..., 2, 0, :], values[..., 1, 0, :])
            and np.array_equal(values[..., 2, 1, :], values[..., 0, 1, :])
            and np.allclose(values[..., :2, 2, :], values[0, :, :2, 2, :],
                            atol=ss.TOL, rtol=0), 'P21f endpoint and AUROC closure')
    return values, pairs


def direction(inputs, i, indices=None):
    data, parent = inputs.arrays, inputs.parent
    arm, old_index = ARMS[i], INDEX[i]
    score = np.stack([parent.raw_scores(arm, mode)[:, :2] for mode in ss.MODES])
    index = data['assignment'] if indices is None else data['assignment'][indices]
    values, pairs = evaluate(data['y'], score[..., 0], score[..., 1], data['gate'], index)
    z = contrasts(values, pairs)
    flags = se.flags(z)
    prior = data['prior'][i]
    require(np.array_equal(flags[0, [0, 1, 9, 10]], prior[[0, 1, 4, 5]])
            and np.allclose(values[0, :, :, 2], parent.full[old_index, :, :3], atol=ss.TOL, rtol=0)
            and np.allclose(z[0, :, :4].reshape(len(ss.MODES), 2, 2).swapaxes(0, 1),
                            parent.preference[old_index], atol=ss.TOL, rtol=0),
            f'P21d original direction {arm}')
    old_values, old_pairs = se.read(*inputs.p21e, i)
    require(np.allclose(values[0], old_values[:, :, 0], atol=ss.TOL, rtol=0)
            and np.array_equal(np.broadcast_to(pairs[0], old_pairs[:, :, 0].shape), old_pairs[:, :, 0]),
            f'P21e original direction {arm}')
    level, draw = data['condition_draws'].T
    move = ss.MOVES.index('positive')
    conditional = se.flags(contrasts(old_values[level, move, draw], old_pairs[level, move, draw]))
    return dict(metrics=values, pairs=pairs, flags=flags, conditional_flags=conditional)


def audit_baseline(original):
    by = groups()
    expected = ((17, 10), (22, 21), (39, 31), (0, 0))
    both, joint = (se.NAMES.index(k) for k in ('both', 'joint'))
    require(tuple(tuple(original[by[name]][:, [both, joint]].sum(0)) for name in by) == expected,
            'P21e original both/joint counts')


def fields(i, stamp):
    return dict(index=i, source_index=int(INDEX[i]), stamp=stamp, arm=ARMS[i])


def part_path(folder, i):
    return folder / 'pieces' / f'{i:03d}'


def worker(i):
    inputs, dst, stamp, verify = CURRENT
    path = part_path(dst, i)
    meta = fields(i, stamp)
    if not verify and (path / 'accepted.json').is_file():
        ts.accepted_part(path, meta, PIECE)
        arrays = dict(flags=ts.open_array(path, 'flags'))
    else:
        require(verify or time.time() < END, 'P21f execution window ended')
        start = time.process_time()
        arrays = direction(inputs, i)
        ts.save_part(path, meta, arrays, verify, start)
    return hashfile(path / 'accepted.json'), arrays['flags'][0].tolist()


def placement(folder, mark):
    cfg = load(folder / 'config.json')
    spec = mark['spec']
    require(cfg['tag'] == TAG and cfg['plan'] == PLAN and cfg['run'] == folder.name
            and cfg['parents'] == [run_dir(k).name for k in (ts.NAME, ss.TAG)]
            and cfg['authorization'] == AUTH and cfg['budgets'] == GUARD
            and cfg['scope'] == scope(mark) and mark['sealed'] <= cfg['created'] < END
            and spec['authorization'] == hashfile(AUTHORITY_SOURCE), 'P21f run configuration')
    return hashfile(folder / 'config.json')


def scope(mark):
    return dict(stamp=mark['stamp'], directions=len(ARMS), assignments=mark['spec']['assignments'],
                input_receipts=mark['spec']['parent'])


def write_run(inputs, mark, workers, verify):
    global CURRENT
    stamp = mark['stamp']
    dst = run_dir(TAG) if verify else allocate(TAG, [run_dir(k).name for k in (ts.NAME, ss.TAG)],
                                               **scope(mark))
    config = placement(dst, mark)
    hashes = {k: s.rs.stable_array(dst / (k + '.npy'), inputs.arrays[k], verify) for k in GLOBALS}
    queries = dst / 'queries.json'
    population = keyset(inputs.queries)
    s.rs.fixed(queries, dict(population=population, rows=inputs.queries), verify)
    receipts, flags = [], []
    started = time.monotonic()
    CURRENT = inputs, dst, stamp, verify
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            for receipt, flag in pool.imap(worker, range(len(ARMS)), chunksize=1):
                receipts.append(receipt)
                flags.append(flag)
                if len(receipts) % 20 == 0 or len(receipts) == len(ARMS):
                    print('directions', len(receipts), '/', len(ARMS),
                          'seconds', round(time.monotonic() - started, 1), flush=True)
    finally:
        CURRENT = None
    audit_baseline(np.array(flags, dtype=bool))
    require(check() == mark and (verify or time.time() < END), 'P21f final scope check')
    core = dict(stamp=stamp, run=dst.name, config=config, population=population,
                arrays=hashes, queries=hashfile(queries), pieces=receipts)
    s.rs.fixed(dst / 'accepted.json', core, verify)
    s.rs.fixed(ARCHIVE / 'accepted.json', dict(run=dst.name, stamp=stamp,
                                               sha256=hashfile(dst / 'accepted.json')), verify)
    print('accepted', dst, 'verify', verify, flush=True)


def open_run():
    mark = check()
    root = run_dir(TAG)
    receipt_path = root / 'accepted.json'
    receipt = load(receipt_path)
    pointer = load(ARCHIVE / 'accepted.json')
    require(receipt['run'] == root.name == pointer['run']
            and receipt['stamp'] == mark['stamp'] == pointer['stamp']
            and receipt['config'] == placement(root, mark) and pointer['sha256'] == hashfile(receipt_path)
            and len(receipt['pieces']) == len(ARMS) and set(receipt['arrays']) == set(GLOBALS)
            and receipt['queries'] == hashfile(root / 'queries.json'), 'P21f top receipt')
    arrays = {}
    for key, sha in receipt['arrays'].items():
        path = root / (key + '.npy')
        require(hashfile(path) == sha, f'P21f array {key}')
        arrays[key] = ts.open_array(root, key)
    query = load(root / 'queries.json')
    require(query['population'] == receipt['population'] == keyset(query['rows'])
            and np.array_equal(INDEX, arrays['index'])
            and [r['index'] for r in query['rows']] == list(range(len(arrays['y']))),
            'P21f image and direction index')
    return root, receipt, Inputs(arrays, query['rows'])


def read_part(root, receipt, i):
    path = part_path(root, i)
    require(hashfile(path / 'accepted.json') == receipt['pieces'][i], 'P21f piece hash')
    ts.accepted_part(path, fields(i, receipt['stamp']), PIECE)
    return {k: ts.open_array(path, k) for k in PIECE}


def smoke(inputs):
    index, matching = (inputs.arrays[k] for k in ('assignment', 'matching'))
    truth = inputs.arrays['truth'][index[1:, 0]]
    hits = set()
    for label in range(len(TRUTH)):
        for j in range(len(LEVELS)):
            eligible = np.flatnonzero((truth == label) & matching[1:, j]) + 1
            hits.update(eligible[:2])
    for image in FOCUS_IMAGES:
        hits.update((np.flatnonzero((index[:, 0] == image) & matching[:, 3]))[:2])
        hits.update((np.flatnonzero((index[:, 0] == image) & matching[:, 4]))[:2])
    cases = np.array([0, *sorted(hits)])
    grid_first, scale_first, _, focus = (ids[0] for ids in groups().values())
    winning_scale = next(i for i in groups()['scale']
                         if np.all(inputs.arrays['prior'][i, [0, 1, 4, 5]]))
    arms = sorted({grid_first, scale_first, focus, winning_scale, ARMS.index('CT4055')})
    result = {i: direction(inputs, i, cases) for i in arms}
    print('smoke cases', len(cases), 'directions', [ARMS[i] for i in arms],
          'swaps per matching', (matching.sum(0)-1).tolist(),
          'conditional draws', np.bincount(inputs.arrays['condition_draws'][:, 0]).tolist(), flush=True)
    return cases, result


def main():
    cli = ArgumentParser()
    cli.add_argument('action', nargs='?', choices=('test', 'smoke', 'seal', 'check', 'run'))
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--verify', action='store_true')
    cli.add_argument('--workers', type=int, default=8)
    args = cli.parse_args()
    action = 'smoke' if args.smoke else (args.action or ('run' if args.verify else None))
    if action is None or args.workers < 1 or args.smoke and args.action not in (None, 'smoke'):
        cli.error('select one action and use at least one worker')
    if args.verify and action != 'run':
        cli.error('--verify applies to run')
    if action == 'test':
        tests = unittest.defaultTestLoader.loadTestsFromName('test_ee')
        result = unittest.TextTestRunner(verbosity=2).run(tests)
        require(result.wasSuccessful() and result.testsRun and not result.skipped, 'P21f tests')
        return
    require(socket.gethostname().split('.')[0] == GUARD['host'], 'P21f approved CPU host')
    if action == 'check':
        print(check()['stamp'])
        return
    if action == 'smoke':
        smoke(load_inputs())
        return
    require(args.verify or time.time() < END, 'P21f execution window ended')
    if action == 'seal':
        spec = protocol()
        s.rs.fixed(LOCK, dict(spec=spec, stamp=digest(spec)), False)
        print('sealed', check()['stamp'], LOCK)
        return
    mark = check()
    write_run(load_inputs(), mark, args.workers, args.verify)


if __name__ == '__main__':
    main()
