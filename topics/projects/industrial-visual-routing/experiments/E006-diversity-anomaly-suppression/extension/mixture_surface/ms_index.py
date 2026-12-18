"""P44 reversible index in risk, CP block, CP, action and risk state order."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np

import ms_grid as h
import ms_run as scan
import su_index as surface
from ms_grid import AUTH, CP, DS, HERE, R, REF, RISK, ROOT
from ms_grid import allocate, digest, hashfile, install, load, require, run_dir, s
from su_index import ACTIONS, COLUMNS, TARGET, draw, fold, index_product, local_codes
from su_index import reduce_columns, replay, write_array, write_book

LOCK = ROOT / 'index.json'
P33 = HERE.parent / 'tri_everywhere'
FILES = (
    'PLAN.md', 'ms_grid.py', 'ms_run.py', 'ms_index.py', 'test_ms_index.py',
    *(f'../threshold_surface/{name}' for name in surface.FILES),
)
sys.path.insert(0, str(P33))
require(tuple(h.TRIPLES) == tuple(surface.h.TRIPLES) and REF == surface.REF,
        'P44 inherits the eight P34 actions and 24 references')


def tag(d):
    return 'mixture-surface-index-' + d


def bind(source, namespace):
    """Reuse a stage with the caller's private globals and original defaults."""
    fn = FunctionType(source.__code__, namespace, source.__name__, source.__defaults__,
                      source.__closure__)
    fn.__kwdefaults__ = source.__kwdefaults__
    return fn


@lru_cache(maxsize=None)
def private_stage(stem):
    name = '_ms_' + stem
    spec = spec_from_file_location(name, P33 / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def coordinate_width(axes, jobs, n):
    # Each risk and concentration axis has its own index. Only the total
    # number of accepted full points can approach the downstream slot limit.
    limit = np.iinfo(np.uint16).max + 1
    require(0 <= n < 2**32 and len(axes[CP]) <= limit and
            all(len(axes[key]) <= limit for key in RISK), 'P44 coordinate or slot width')
    require(all((b - a) * len(ACTIONS) * len(axes[key]) <= 2**31
                for key, a, b in jobs), 'P44 tile-local coordinate width')


def scratch(*, dir, prefix):
    return TemporaryDirectory(dir=dir, prefix=prefix.replace('p34-', 'p44-', 1))


_index = dict(vars(surface), __name__=__name__, __file__=__file__, h=h, scan=scan,
              HERE=HERE, ROOT=ROOT, LOCK=LOCK, R=R, FILES=FILES, AUTH=AUTH,
              allocate=allocate, tag=tag, TemporaryDirectory=scratch)
_surface_positions = bind(surface.positions, _index)
_surface_spec = bind(surface.spec, _index)


def positions(grid, jobs, expected):
    coordinate_width(grid[2], jobs, expected)
    return _surface_positions(grid, jobs, expected)


def spec(grid):
    coordinate_width(grid[2], scan.tasks(grid[2]), total(grid))
    return _surface_spec(grid)


_index.update(positions=positions, spec=spec)
for _name in ('total', 'check', 'seal', 'library', 'slices', 'build', 'read_index'):
    _index[_name] = bind(getattr(surface, _name), _index)
    globals()[_name] = _index[_name]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('seal', *DS))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    install()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ('index-' + args.action + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'seal':
            seal(args.verify)
        else:
            build(args.action, args.verify)
