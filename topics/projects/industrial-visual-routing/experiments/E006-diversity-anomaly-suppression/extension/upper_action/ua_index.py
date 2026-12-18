"""P45 reversible index of every accepted complete threshold position."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys

import numpy as np

import ua_grid as u
import ua_run as scan
import sr_index as previous
from authority import install
from common6 import keyset
from statistics6 import _prepare
from ua_grid import (ACTIONS, AUTH, COLUMNS, CP, DS, HERE, LEVELS, R, REF, RISK, ROOT,
                     SPLITS, allocate, bind, digest, hashfile, load, require, run_dir, s)

P33 = previous.P33
surface = previous.surface
TARGET, draw, fold = surface.TARGET, surface.draw, surface.fold
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'ua_grid.py', 'ua_run.py', 'ua_index.py', 'test_ua_index.py',
         '../signal_range/sr_index.py', *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}


def tag(dataset):
    return 'upper-action-index-' + dataset


@lru_cache(maxsize=None)
def private_stage(stem):
    """Keep P45's worker state separate from the signed historical stages."""
    name = '_ua_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def library(dataset, grid=None, *, signals=True):
    """Return the original FP64 product scores and the accepted gate observations."""
    if signals and grid is None:
        grid = scan.open_grid()
    _, _, inputs = scan_receipt(grid)
    signed = inputs['datasets'][dataset]
    prepared, order, features = [], [], []
    for phase in ('cal', 'test'):
        samples, scores = u.read_scores(dataset, phase)
        require(keyset(samples) == signed[phase] and set(scores) == set(COLUMNS),
                f'P45 original score provenance {dataset} {phase}')
        values = np.column_stack([scores[label] for label in COLUMNS])
        part = _prepare(dataset, phase, samples, values, COLUMNS, {})
        sequence = np.argsort([row['id'] for row in samples], kind='stable')
        require(np.array_equal(part.scores.view(np.uint64), values[sequence].view(np.uint64)),
                f'P45 FP64 row order {dataset} {phase}')
        if signals:
            axes = grid[2]
            batch = np.stack([axes[f'{key}-{phase}-{dataset}'] for key in (*RISK, CP)])
            require(batch.shape == (len(RISK) + 1, len(samples)) and batch.dtype == np.float64
                    and np.isfinite(batch).all(), f'P45 signal coverage {dataset} {phase}')
            features.append(batch)
        order.append(sequence + sum(len(p.samples) for p in prepared))
        prepared.append(part)
    cal, test = prepared
    require(not (cal.groups & test.groups or cal.ids & test.ids)
            and list(cal.products) == list(test.products) == signed['cats'], 'P45 split integrity')
    products = fold.products(cal, test, order)
    if not signals:
        return cal, test, order, products, None, None
    joined = np.column_stack(features)
    return cal, test, order, products, joined[:-1], joined[-1]


# Coordinate validation and score interning use P34's exact threshold boundaries.
positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
index_product = bind(surface.index_product, dict(vars(surface), ACTIONS=ACTIONS))
_index = dict(vars(previous), __name__=__name__, __file__=__file__, ROOT=ROOT, R=R, HERE=HERE,
              LOCK=LOCK, FILES=FILES, RISK=RISK, RISK_ID=RISK_ID, LEVELS=LEVELS, scan=scan,
              COLUMNS=COLUMNS, ACTIONS=ACTIONS, positions=positions, index_product=index_product,
              library=library, tag=tag, allocate=allocate)
_index['axis_hash'] = lru_cache(maxsize=16)(bind(previous.axis_hash.__wrapped__, _index))
_base_spec = bind(previous.spec, _index)


def spec(grid=None):
    design = _base_spec(grid)
    design['parents'][scan.P40] = hashfile(run_dir(scan.P40) / 'accepted.json')
    return design


_index['spec'] = spec
for _name in ('check_axes', 'scan_receipt', 'total', 'check', 'seal', 'slices', 'build', 'read_index'):
    _index[_name] = bind(getattr(previous, _name), _index)
    globals()[_name] = _index[_name]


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
