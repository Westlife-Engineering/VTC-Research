"""Recompute P62 native product readings and single-deletion margins."""
import tp_index as ix
import pkb_points as previous
from tp_index import R, REF, ROOT, bind, hashfile, require, scan

DEST = ROOT / 'points'
point = ix.private_stage('te_points')
point.SCRATCH = R / 'tmp' / 'tp-points-kernel'
require(tuple(point.REF) == REF and point.draw is ix.draw, 'P62 point control order')

_points = dict(previous._points, __name__=__name__, __file__=__file__, ix=ix, ROOT=ROOT, R=R,
               DEST=DEST, point=point, scan=scan)
_shared_design = bind(previous._shared_design, _points)


def design(dataset, record, grid=None):
    spec = _shared_design(dataset, record, grid)
    spec['third_peak'] = spec.pop('range')
    spec['sources']['../peak_balance/pkb_points.py'] = hashfile(ix.HERE.parent / 'peak_balance/pkb_points.py')
    spec['sources']['../signal_range/sr_points.py'] = hashfile(point.HERE / '../signal_range/sr_points.py')
    return spec


_points['design'] = design
for _name in ('check', 'verify_points', 'run', 'main'):
    _points[_name] = bind(getattr(previous, _name), _points)
    globals()[_name] = _points[_name]


if __name__ == '__main__':
    main()
