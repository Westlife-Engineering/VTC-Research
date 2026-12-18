"""Recompute P58 native product readings and single-deletion margins."""
import lk_index as ix
import sr_points as previous
from lk_index import DS, R, REF, ROOT, bind, hashfile, require, scan

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'lk-points-kernel'
require(tuple(point.REF) == REF and point.draw is ix.draw, 'P58 point control order')

_scope = dict(vars(previous), __name__=__name__, __file__=__file__, ix=ix, ROOT=ROOT, R=R,
              DEST=DEST, point=point, scan=scan)
_base_design = bind(previous.design, _scope)


def design(dataset, record, grid=None):
    spec = _base_design(dataset, record, grid)
    spec['linked_concentration'] = spec.pop('range')
    source = '../signal_range/sr_points.py'
    spec['sources'][source] = hashfile(point.HERE / source)
    return spec


_scope['design'] = design
for _name in ('check', 'verify_points', 'run'):
    _scope[_name] = bind(getattr(previous, _name), _scope)
    globals()[_name] = _scope[_name]


if __name__ == '__main__':
    from argparse import ArgumentParser
    import os

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 12, 'CPU only')
    ix.install()
    run(args.dataset, args.workers, args.verify)
