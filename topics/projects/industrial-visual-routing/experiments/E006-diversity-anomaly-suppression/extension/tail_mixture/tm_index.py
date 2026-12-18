"""P39 reversible index using the accepted scan and the P37 index implementation."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
from types import FunctionType, SimpleNamespace

import tm_data as t
import tm_run as scan_source
import sr_index as previous
from tm_data import (AUTH, CP, DS, HERE, LEVELS, R, REF, RISK, ROOT, SPLITS, digest, h,
                     hashfile, install, load, require, run_dir, s)
from sr_index import (ACTIONS, COLUMNS, P33, TARGET, draw, fold, index_product, reduce_columns,
                      surface, write_array, write_book)

LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'tm_data.py', 'tm_run.py', 'tm_index.py', 'test_tm_index.py',
         '../signal_range/sr_index.py', *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {key: i for i, key in enumerate(RISK)}
scan = SimpleNamespace(TAG=scan_source.TAG, check=scan_source.check, order=scan_source.order,
                       open_grid=scan_source.open_grid, read=scan_source.read, tasks=scan_source.tasks,
                       name=scan_source.name, rel=previous.scan.rel)


def tag(dataset):
    return 'mixture-index-' + dataset


@lru_cache(maxsize=None)
def private_stage(stem):
    """Give each P33 stage its own P39 globals and worker state."""
    name = '_tm_' + stem
    spec = spec_from_file_location(name, P33 / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _reuse(function, namespace):
    bound = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__,
                         function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


positions = _reuse(previous.positions, dict(previous.positions.__globals__, scan=scan, __name__=__name__))
_index = dict(vars(previous), __name__=__name__, __file__=__file__, ROOT=ROOT, HERE=HERE,
              LOCK=LOCK, FILES=FILES, RISK=RISK, RISK_ID=RISK_ID, LEVELS=LEVELS, scan=scan,
              tag=tag, positions=positions)
_index['axis_hash'] = lru_cache(maxsize=16)(_reuse(previous.axis_hash.__wrapped__, _index))
for _name in ('check_axes', 'scan_receipt', 'total', 'spec', 'check', 'seal', 'library', 'slices',
              'build', 'read_index'):
    _index[_name] = _reuse(getattr(previous, _name), _index)
    globals()[_name] = _index[_name]


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)
