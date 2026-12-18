"""P34. Run the original product bootstrap on P34's independent, reversible index."""
from argparse import ArgumentParser
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
from types import SimpleNamespace

import su_index as ix
from su_index import DS, HERE, ROOT, require, hashfile

SOURCE = HERE.parent / 'tri_everywhere'
sys.path.insert(0, str(SOURCE))
import te_index as previous


def bind(stage, source, prefix):
    key = 'surface_' + stage
    mod_spec = spec_from_file_location(key, SOURCE / source)
    module = module_from_spec(mod_spec)
    sys.modules[key] = module
    mod_spec.loader.exec_module(module)
    require(tuple(module.REF) == tuple(ix.REF) and tuple(module.DS) == tuple(DS)
            and module.draw is ix.draw, 'reference order and bootstrap definition')
    module.g = SimpleNamespace(HERE=SOURCE, ROOT=ROOT, TOTAL=ix.total(), read_index=ix.read_index,
                               library=ix.library, check=ix.check, tag=ix.tag)
    module.ROOT = ROOT
    module.tag = lambda d: prefix + d
    original = module.spec

    def spec(d):
        inputs = original(d)
        inputs['surface'] = {name: hashfile(HERE / name)
                             for name in ('su_index.py', 'su_replay.py', 'su_grid.py', 'PLAN.md')}
        return inputs

    module.spec = spec
    return module


boot = bind('product', 'te_bootstrap.py', 'surface-bootstrap-')
joint = bind('joint', 'te_joint.py', 'surface-joint-')
joint.boot = boot


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('paired', 'joint'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 20, 'CPU only')
    ix.install()
    with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        module = boot if args.action == 'paired' else joint
        module.run(args.dataset, args.workers, args.verify)
