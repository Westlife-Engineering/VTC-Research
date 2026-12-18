"""Recompute the observed product metrics and omissions of every P44 pass."""
from argparse import ArgumentParser
import os

import ms_index as ix
import su_points as surface
from ms_index import DS, R, REF, ROOT, hashfile, require

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'p44-points-kernel'
require(tuple(point.REF) == REF and point.draw is ix.draw, 'P44 control order')

_points = dict(vars(surface), __name__=__name__, __file__=__file__, ix=ix, h=ix.h, scan=ix.scan,
               HERE=ix.HERE, ROOT=ROOT, R=R, DEST=DEST, point=point, TemporaryDirectory=ix.scratch)
_surface_design = ix.bind(surface.design, _points)
_surface_run = ix.bind(surface.run, _points)


def design(d, record):
    spec = _surface_design(d, record)
    name = '../threshold_surface/su_points.py'
    spec['sources'][name] = hashfile(point.HERE / name)
    return spec


def run(d, workers, verify):
    point.SCRATCH.mkdir(exist_ok=True)
    _surface_run(d, workers, verify)


_points['design'] = design
for _name in ('check', 'verify_points'):
    _points[_name] = ix.bind(getattr(surface, _name), _points)
    globals()[_name] = _points[_name]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
