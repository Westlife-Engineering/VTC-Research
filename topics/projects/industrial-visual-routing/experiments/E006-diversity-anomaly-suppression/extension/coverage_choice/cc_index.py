"""P52 reversible product score index for all complete positions."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

import cc_grid as u
import cc_run as scan
from authority import allocate, install
from common6 import digest, hashfile, require, run_dir

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(EXT / 'dual_scale'))
import du_index as previous

bind, surface, fold, draw, TARGET = previous.bind, previous.surface, previous.fold, previous.draw, previous.TARGET
P33 = previous.P33
ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC = previous.STATIC
STATIC_COLUMNS = tuple(COLUMNS.index(name) for name in STATIC)
require(set(STATIC) <= set(COLUMNS) and COLUMNS[:len(REF)] == REF, 'P52 score column layout')
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'cc_grid.py', 'cc_run.py', 'cc_index.py', 'test_cc_index.py', '../dual_scale/du_index.py',
         *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Keep P52 worker state independent of the signed historical stages."""
    name = '_cc_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
_index = dict(vars(previous), __name__=__name__, __file__=__file__, u=u, scan=scan, ACTIONS=ACTIONS,
              COLUMNS=COLUMNS, DS=DS, R=R, REF=REF, RISK=RISK, ROOT=ROOT, HERE=HERE, LOCK=LOCK,
              FILES=FILES, RISK_ID=RISK_ID, STATIC_COLUMNS=STATIC_COLUMNS, positions=positions, tag=tag)
for _name in ('scan_receipt', 'total', 'spec', 'check', 'library', 'slices',
              'write_book', 'read_index'):
    _index[_name] = bind(getattr(previous, _name), _index)
    globals()[_name] = _index[_name]


def index_product(part, risks, masks, groups, data, out):
    """Index every complete position and retain its independent FP64 witness."""
    out[:len(REF)] = [part.register(row) for row in part.reps[:len(REF)]]
    residual = out[len(REF):]
    local_masks = masks[part.seq]
    checks = []
    for risk, axis, group in groups:
        signal = risks[risk, part.seq]
        columns, lines, states = (data[key][group] for key in ('u', 'line', 'state'))
        lane = columns.astype(np.int32) * len(ACTIONS) + lines
        for key, first, stop in fold.runs(lane):
            column, line = divmod(key, len(ACTIONS))
            action = ACTIONS[line]
            low, upper, background = part.reps[action]
            eligible = local_masks[:, column]
            thresholds = axis[states[first:stop]]
            codes = previous.lane_codes(part, signal, thresholds, np.where(eligible, upper, background), low)
            residual[group][first:stop] = codes
            checks.append((codes, signal, thresholds, eligible, action))
    require(int(out.max()) + 1 == len(part.table), 'P52 candidate codebook coverage')
    static = np.asarray([part.register(part.reps[k]) for k in STATIC_COLUMNS], dtype=np.uint32)
    require(max(int(out.max()), int(static.max())) + 1 == len(part.table), 'P52 static codebook coverage')
    return static, checks


def seal(verify):
    grid = scan.open_grid()
    design = spec(grid)
    draw.fixed(LOCK, dict(spec=design, stamp=digest(design)), verify)
    print('P52 index signed', check(grid), flush=True)


def build(dataset, verify):
    start = time.monotonic()
    grid = scan.open_grid()
    stamp = check(grid)
    base, _, axes = grid
    jobs = scan.tasks()
    n = total(grid)
    require(0 < n < 2**32, 'P52 complete point count')
    path = (run_dir(tag(dataset)) if verify else
            allocate(tag(dataset), [base.name], dataset=dataset, stamp=stamp))
    cal, test, _, parts, risks, masks = library(dataset, grid)
    offsets, data = positions(grid, jobs, n)
    groups = slices(axes, jobs, offsets)
    index = np.full((len(parts), len(REF) + n), np.iinfo(np.uint32).max, np.uint32)
    static = np.empty((len(parts), len(STATIC)), dtype=np.uint32)
    hashes, sizes = {}, []
    with TemporaryDirectory(prefix='cc-index-', dir=R / 'tmp') as folder:
        scratch = Path(folder)
        for i, part in enumerate(parts):
            static[i], probes = index_product(part, risks, masks, groups, data, index[i])
            sizes.append(len(part.table))
            name = f'code{i:02d}'
            hashes[name] = write_book(scratch, path / (name + '.npy'), part, static[i], probes, verify)
            print('indexed P52', dataset, part.category, n, sizes[-1], round(time.monotonic() - start, 2),
                  flush=True)
        owners, slots = surface.reduce_columns(index[:, len(REF):])
        for name, value in dict(index=index, offsets=offsets, owners=owners, slots=slots, static=static).items():
            hashes[name] = surface.write_array(scratch, path / (name + '.npy'), value, verify)
    info = dict(stamp=stamp, dataset=dataset, run=path.name, config=hashfile(path / 'config.json'),
                cal=cal.sha256, test=test.sha256, categories=list(test.products), shapes=sizes,
                distinct=len(owners), files=hashes)
    require(stamp == check(), 'P52 index source drift')
    draw.fixed(path / 'accepted.json', info, verify)
    print('accepted P52 index', dataset, verify, sum(sizes), len(owners), round(time.monotonic() - start, 2),
          flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)


if __name__ == '__main__':
    main()
