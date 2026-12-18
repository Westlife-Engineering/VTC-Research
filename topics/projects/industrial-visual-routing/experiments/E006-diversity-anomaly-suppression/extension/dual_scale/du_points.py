"""Recompute P47 native product readings and single-deletion margins."""
from argparse import ArgumentParser
import os

import du_index as ix
import sr_points as previous

from du_index import DS, R, REF, ROOT, hashfile, require, scan
from ua_grid import bind

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'du-points-kernel'
require(tuple(point.REF) == REF and point.draw is ix.draw, 'P47 point control order')

_points = dict(vars(previous), __name__=__name__, __file__=__file__, ix=ix, ROOT=ROOT,
               DEST=DEST, point=point, scan=scan)
_shared_design = bind(previous.design, _points)


def design(dataset, record, grid=None):
    spec = _shared_design(dataset, record, grid)
    spec['dual_scale'] = spec.pop('range')
    source = '../signal_range/sr_points.py'
    spec['sources'][source] = hashfile(point.HERE / source)
    return spec


_points['design'] = design
for _name in ('check', 'verify_points', 'run'):
    _points[_name] = bind(getattr(previous, _name), _points)
    globals()[_name] = _points[_name]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)


if __name__ == '__main__':
    main()
