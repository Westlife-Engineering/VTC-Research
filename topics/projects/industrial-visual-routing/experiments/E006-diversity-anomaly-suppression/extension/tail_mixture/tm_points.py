"""P39 verification of every accepted point's original readings and omission margins."""
from argparse import ArgumentParser
import os

import tm_index as ix
import sr_points as previous
from tm_index import DS, R, REF, ROOT, h, hashfile, require, scan

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'tm-points-kernel'
require(tuple(point.REF) == REF and point.draw is ix.draw, 'P39 point control order')

_points = dict(vars(previous), __name__=__name__, __file__=__file__, ix=ix, ROOT=ROOT,
               DEST=DEST, point=point, scan=scan)
_shared_design = ix._reuse(previous.design, _points)


def design(dataset, record, grid=None):
    spec = _shared_design(dataset, record, grid)
    source = '../signal_range/sr_points.py'
    spec['sources'][source] = hashfile(point.HERE / source)
    return spec


_points['design'] = design
for _name in ('check', 'verify_points', 'run'):
    _points[_name] = ix._reuse(getattr(previous, _name), _points)
    globals()[_name] = _points[_name]


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
