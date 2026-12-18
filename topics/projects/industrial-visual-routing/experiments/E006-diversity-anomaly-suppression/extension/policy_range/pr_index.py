"""P56 reversible per-product FP64 index of every complete scan position."""
import builtins
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pr_grid as u

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(EXT / 'coverage_choice'))
import cc_index as previous

# P26c uses the same filename, and the P33 workers import that older module by name.
_scan_spec = spec_from_file_location('_pr_scan', HERE / 'pr_run.py')
scan = module_from_spec(_scan_spec)
sys.modules[_scan_spec.name] = scan
_scan_spec.loader.exec_module(scan)

bind, surface, fold, draw, TARGET = previous.bind, previous.surface, previous.fold, previous.draw, previous.TARGET
allocate, install, digest = previous.allocate, previous.install, previous.digest
hashfile, require, run_dir = previous.hashfile, previous.require, previous.run_dir
P33 = previous.P33
ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC = previous.STATIC
STATIC_COLUMNS = tuple(COLUMNS.index(name) for name in STATIC)
require(COLUMNS[:len(REF)] == REF and len(COLUMNS) <= 256 and ACTIONS.shape == (32, 3),
        'P56 score column layout')
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'pr_grid.py', 'pr_run.py', 'pr_index.py', 'test_pr_index.py',
         '../coverage_choice/cc_index.py', '../dual_scale/du_index.py',
         *(f'../threshold_surface/{name}' for name in surface.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Load separate P33 worker globals for this experiment."""
    name = '_pr_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def write_book(scratch, path, part, static, probes, verify):
    # Replay every witness while bounding the per-image temporary matrices on 16,400-state lanes.
    blocks = ((ids[first:first + 512], signal, thresholds[first:first + 512], eligible, action)
              for ids, signal, thresholds, eligible, action in probes
              for first in range(0, len(ids), 512))
    return _write_book(scratch, path, part, static, blocks, verify)


def print_index(message, *args, **kwargs):
    builtins.print(message.replace('P52', 'P56'), *args, **kwargs)


positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
_scope = dict(previous._index)
_scope.update(vars(previous))
_scope.update(globals())
_scope.update(previous=previous.previous, print=print_index)
_write_book = bind(previous.write_book, _scope)
for _name in ('scan_receipt', 'total', 'spec', 'check', 'library', 'slices',
              'read_index', 'index_product', 'seal', 'build', 'main'):
    _scope[_name] = bind(getattr(previous, _name), _scope)
    globals()[_name] = _scope[_name]


if __name__ == '__main__':
    main()
