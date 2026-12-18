"""P59 reversible FP64 score index for every complete position."""
import builtins
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import ck_grid as u
import ck_run as scan

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(EXT / 'coverage_choice'))
import cc_index as previous

bind, surface, fold, draw, TARGET = previous.bind, previous.surface, previous.fold, previous.draw, previous.TARGET
allocate, install = previous.allocate, previous.install
digest, hashfile, require, run_dir = previous.digest, previous.hashfile, previous.require, previous.run_dir
P33 = previous.P33
ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC = previous.STATIC
STATIC_COLUMNS = tuple(COLUMNS.index(name) for name in STATIC)
require(COLUMNS[:len(REF)] == REF and len(COLUMNS) <= 256 and u.WIDTH == 1
        and ACTIONS.shape == (72, 3), 'P59 score layout')
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'ck_grid.py', 'ck_run.py', 'ck_index.py', 'test_ck_index.py',
         '../coverage_choice/cc_index.py', '../dual_scale/du_index.py',
         *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Keep P59 worker state independent of signed historical stages."""
    name = '_ck_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def print_index(message, *args, **kwargs):
    builtins.print(message.replace('P52', 'P59'), *args, **kwargs)


positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
_scope = dict(previous._index)
_scope.update(vars(previous))
_scope.update(globals())
_scope.update(previous=previous.previous, print=print_index)
# The P52 encoder reads the third action only when a mask is false.
for _name in ('scan_receipt', 'total', 'spec', 'check', 'library', 'slices', 'write_book',
              'read_index', 'index_product', 'seal', 'build', 'main'):
    _scope[_name] = bind(getattr(previous, _name), _scope)
    globals()[_name] = _scope[_name]


if __name__ == '__main__':
    main()
