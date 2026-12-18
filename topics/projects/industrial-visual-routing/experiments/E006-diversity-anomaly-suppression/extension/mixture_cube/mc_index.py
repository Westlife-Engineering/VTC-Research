"""P42 coordinate and product codebooks using the P40 index implementation."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
from types import FunctionType

import mc_scan
import mc_run as scan

import fc_index as previous
from fc_index import (ARMS, COLUMNS, DS, FULL_BIT, NREF, P33, PHASES, R, REF, SHARED, TARGET,
                      AUTH, allocate, compact, digest, draw, fold, hashfile, inputs, install, library,
                      load, narrow, require, run_dir, surface)
from mc_scan import GATES, HERE, PREFIX, RISKS, ROOT, WIDTH

DEST = ROOT / 'positions'
CUBE = WIDTH ** 3
GATE_COUNT = len(GATES)
FILES = (
    'PLAN.md', 'mc_index.py', 'test_mc_index.py', 'mc_scan.py', 'mc_run.py',
    '../full_cube/fc_index.py', '../full_cube/fc_inputs.py', '../full_cube/fc_scan.py',
    '../threshold_surface/su_index.py', '../operations/axis_fold.py', '../operations/axis_draw.py',
    '../authority.py', '../../statistics6.py', '../../common6.py',
)


class ScannerBinding:
    FIELDS = previous.fc_scan.FIELDS

    def __getattr__(self, name):
        return getattr(mc_scan, name)


def bind(source, namespace, defaults=None):
    """Reuse a P40 function with the private P42 stage variables."""
    fn = FunctionType(source.__code__, namespace, source.__name__,
                      source.__defaults__ if defaults is None else defaults, source.__closure__)
    fn.__kwdefaults__ = source.__kwdefaults__
    fn.__doc__ = source.__doc__
    return fn


@lru_cache(maxsize=None)
def private_stage(stem):
    name = '_mc_' + stem
    spec = spec_from_file_location(name, P33 / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tag(d):
    return 'mixture-cube-index-' + d


require(WIDTH == previous.WIDTH and GATE_COUNT > 0 and
        getattr(mc_scan, 'FIELDS', ScannerBinding.FIELDS) == ScannerBinding.FIELDS,
        'P42 inherits the P40 action cube and diagnosis signature')

_index = dict(vars(previous), __name__=__name__, __file__=__file__,
              fc_scan=ScannerBinding(), scan=scan, HERE=HERE, ROOT=ROOT, PREFIX=PREFIX,
              FILES=FILES, DEST=DEST, GATES=GATES, GATE_COUNT=GATE_COUNT, CUBE=CUBE,
              private_stage=private_stage, tag=tag)
for _name in ('total', 'position_spec', 'positions', 'read_positions', 'check', 'seal',
              'register', 'build_arrays', 'build', 'read_index'):
    _defaults = (None, GATE_COUNT) if _name == 'positions' else None
    _index[_name] = bind(getattr(previous, _name), _index, _defaults)
    globals()[_name] = _index[_name]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only E006 runtime')
    install()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)
