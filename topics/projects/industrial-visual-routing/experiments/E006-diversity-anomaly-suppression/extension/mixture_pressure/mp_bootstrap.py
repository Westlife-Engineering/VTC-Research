"""P43 paired product bootstrap using the signed P33 estimators."""
from argparse import ArgumentParser
import fcntl
from types import SimpleNamespace

import mp_index as ix
from mp_shared import HERE, ROOT, SCRATCH, kernel_os, prepare_cpu, private
from mp_index import DS, draw, hashfile, prior, require

boot = private(prior.P33, 'te_bootstrap')
require(tuple(boot.REF) == ix.REF and tuple(boot.DS) == tuple(DS)
        and boot.draw is draw and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P43 draw definition')
boot.g = SimpleNamespace(HERE=prior.P33, ROOT=ROOT, tag=ix.tag, check=ix.check,
                         read_index=ix.read_index, library=ix.library)
boot.ROOT = ROOT
boot.tag = lambda d: 'mixture-pressure-bootstrap-' + d
boot.alerts = private(prior.P33, 'te_alarms')
boot.alerts.g = SimpleNamespace(ROOT=SCRATCH, draw=draw, require=require, hashfile=hashfile, digest=ix.digest)
boot.precision = private(prior.P33, 'te_precision')
boot.precision.os = kernel_os('TMPDIR', SCRATCH)
original = boot.spec


def spec(d):
    return dict(original(d), mixture_pressure={k: hashfile(HERE / k)
                for k in ('mp_bootstrap.py', 'mp_shared.py', 'mp_index.py')})


boot.spec = spec
joint = private(prior.P33, 'te_joint')
joint.boot = boot
joint.g = SimpleNamespace(HERE=prior.P33, ROOT=SCRATCH)
joint.ROOT = SCRATCH


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    prepare_cpu(args.workers)
    with (ROOT / ('bootstrap-' + args.dataset + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        boot.run(args.dataset, args.workers, args.verify)
