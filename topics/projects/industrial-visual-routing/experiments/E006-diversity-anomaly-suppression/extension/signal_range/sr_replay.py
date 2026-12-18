"""P37 product replays and joint outcomes using the original P33 bootstrap."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import sr_index as ix
from sr_index import DS, HERE, P33, ROOT, hashfile, require


class IndexBinding:
    HERE = P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    library = staticmethod(partial(ix.library, signals=False))
    tag = staticmethod(ix.tag)

    @property
    def TOTAL(self):
        return ix.total()


def bind(source, prefix):
    module = ix.private_stage(source)
    require(tuple(module.REF) == tuple(ix.REF) and tuple(module.DS) == tuple(DS)
            and module.draw is ix.draw and module.draw.REPS == 2000 and module.draw.DRAWS == 2001,
            'range reference order and bootstrap definition')
    module.g = IndexBinding()
    module.ROOT = ROOT
    module.tag = lambda d: prefix + d
    original = module.spec

    def spec(d):
        inputs = original(d)
        inputs['range'] = {name: hashfile(HERE / name)
                           for name in ('PLAN.md', 'sr_data.py', 'sr_index.py', 'sr_replay.py')}
        return inputs

    module.spec = spec
    return module


boot = bind('te_bootstrap', 'range-bootstrap-')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind('te_joint', 'range-joint-')
joint.boot = boot


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('action', choices=('paired', 'joint'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 20, 'CPU only')
    ix.install()
    with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = boot if args.action == 'paired' else joint
        stage.run(args.dataset, args.workers, args.verify)
