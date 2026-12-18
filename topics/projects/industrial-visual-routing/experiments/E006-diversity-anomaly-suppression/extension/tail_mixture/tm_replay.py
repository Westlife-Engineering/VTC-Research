"""P39 paired product draws and the P33 joint comparison, with private stage state."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import tm_index as ix
from tm_index import DS, HERE, P33, ROOT, hashfile, require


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


def bind(stem, prefix):
    stage = ix.private_stage(stem)
    require(tuple(stage.REF) == ix.REF and tuple(stage.DS) == tuple(DS)
            and stage.draw is ix.draw and (ix.draw.REPS, ix.draw.DRAWS) == (2000, 2001),
            'P39 reference order and bootstrap definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.tag = lambda dataset: prefix + dataset
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['range'] = {name: hashfile(HERE / name)
                           for name in ('PLAN.md', 'tm_data.py', 'tm_index.py', 'tm_replay.py')}
        return design

    stage.spec = spec
    return stage


boot = bind('te_bootstrap', 'mixture-bootstrap-')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind('te_joint', 'mixture-joint-')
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
