"""P42 whole-product observed-score and deletion-margin verification."""
from argparse import ArgumentParser
import os

import mc_index as ix
import fc_points as previous

point = ix.private_stage('te_points')
DEST = ix.ROOT / 'points'
point.SCRATCH = ix.R / 'tmp' / 'mc-points-kernel'
h = previous.h

_points = dict(vars(previous), __name__=__name__, __file__=__file__, ix=ix, point=point, DEST=DEST)
_base_design = ix.bind(previous.design, _points)


def design(d, index, grid):
    record = _base_design(d, index, grid)
    record['P40_adapter'] = ix.hashfile(previous.__file__)
    return record


_points['design'] = design
for _name in ('check', 'evaluate', 'fill', 'verify_points', 'run'):
    _points[_name] = ix.bind(getattr(previous, _name), _points)
    globals()[_name] = _points[_name]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=ix.DS)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    ix.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
