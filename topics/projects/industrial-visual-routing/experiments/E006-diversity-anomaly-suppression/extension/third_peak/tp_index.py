"""P62 reversible per-product FP64 index of every complete scan position."""
import builtins
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import sys

import tp_grid as u
import tp_run as scan
import pkb_index as previous

bind, surface, fold, draw, TARGET = previous.bind, previous.surface, previous.fold, previous.draw, previous.TARGET
allocate, install, digest = previous.allocate, previous.install, previous.digest
hashfile, require, run_dir = previous.hashfile, previous.require, previous.run_dir
P33, HERE = previous.P33, u.HERE
ACTIONS, COLUMNS, DS, R, REF, RISK, ROOT = u.ACTIONS, u.COLUMNS, u.DS, u.R, u.REF, u.RISK, u.ROOT
STATIC, STATIC_COLUMNS = previous.STATIC, previous.STATIC_COLUMNS
LOCK = ROOT / 'index.json'
FILES = ('PLAN.md', 'INDEX.md', 'tp_grid.py', 'tp_run.py', 'tp_index.py', 'test_tp_index.py',
         *(f'../peak_balance/{name}' for name in previous.FILES))
RISK_ID = {name: i for i, name in enumerate(RISK)}
require(COLUMNS == previous.COLUMNS and ACTIONS.shape == (3, 3), 'P62 score column layout')


def tag(dataset):
    return f'{u.TAG}-index-{dataset}'


@lru_cache(maxsize=None)
def private_stage(stem):
    """Keep P62 worker state independent of P57 and other signed stages."""
    name = '_tp_' + stem
    definition = spec_from_file_location(name, P33 / (stem + '.py'))
    stage = module_from_spec(definition)
    sys.modules[name] = stage
    definition.loader.exec_module(stage)
    return stage


def print_index(message, *args, **kwargs):
    builtins.print(message.replace('P52', 'P62'), *args, **kwargs)


positions = bind(surface.positions, dict(vars(surface), scan=scan, ACTIONS=ACTIONS))
_scope = dict(previous._scope, __name__=__name__, __file__=__file__, u=u, scan=scan,
              HERE=HERE, ROOT=ROOT, RISK=RISK, ACTIONS=ACTIONS, LOCK=LOCK, FILES=FILES,
              RISK_ID=RISK_ID, tag=tag, positions=positions, print=print_index)
write_book = _scope['write_book'] = previous.write_book
for _name in ('scan_receipt', 'total', 'spec', 'check', 'library', 'slices', 'read_index',
              'index_product', 'seal', 'build', 'main'):
    globals()[_name] = _scope[_name] = bind(getattr(previous, _name), _scope)


if __name__ == '__main__':
    main()
