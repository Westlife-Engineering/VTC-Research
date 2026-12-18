"""P53 reversible FP64 score index for every complete position."""
import builtins
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import ns_grid as u
import ns_run as scan

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(EXT / 'coverage_choice'))
import cc_index as previous

bind, surface, fold, draw, TARGET = previous.bind, previous.surface, previous.fold, previous.draw, previous.TARGET
allocate, install, digest = previous.allocate, previous.install, previous.digest
hashfile, require, run_dir = previous.hashfile, previous.require, previous.run_dir
P33 = previous.P33
ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC = previous.STATIC
STATIC_COLUMNS = tuple(COLUMNS.index(name) for name in STATIC)
require(COLUMNS[:len(REF)] == REF and len(COLUMNS) <= 256, 'P53 score column layout')
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'ns_grid.py', 'ns_run.py', 'ns_index.py', 'test_ns_index.py',
         '../coverage_choice/cc_index.py', '../dual_scale/du_index.py',
         *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Load separate P33 worker globals for P53."""
    name = '_ns_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def print_index(message, *args, **kwargs):
    builtins.print(message.replace('P52', 'P53'), *args, **kwargs)


positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
_scope = dict(previous._index)
_scope.update(vars(previous))
_scope.update(globals())
# The reused product encoder takes lane_codes from the P47 implementation.
_scope.update(previous=previous.previous, print=print_index)
for _name in ('scan_receipt', 'total', 'spec', 'check', 'library', 'slices', 'write_book',
              'read_index', 'index_product', 'seal', 'build', 'main'):
    _scope[_name] = bind(getattr(previous, _name), _scope)
    globals()[_name] = _scope[_name]


if __name__ == '__main__':
    main()
