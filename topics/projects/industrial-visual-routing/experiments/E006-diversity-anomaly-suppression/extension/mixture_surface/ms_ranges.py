"""P44 complete-point identities and largest pointwise-supported rectangles."""
from argparse import ArgumentParser
import fcntl
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import ms_population as a
import ms_points as points
import su_boxes as surface_boxes
import su_ranges as surface
from ms_population import DS, OUT, REF, h, hashfile, ix, pp, require, run_dir, scan

ROOT = h.ROOT / 'ranges'
SCRATCH = h.R / 'tmp' / 'mixture-surface-ranges'
FILES = ('ms_population.py', 'ms_ranges.py', 'ms_points.py', 'ms_replay.py', 'test_ms_ranges.py',
         '../threshold_surface/su_population.py', '../threshold_surface/su_ranges.py',
         '../threshold_surface/su_boxes.py', '../threshold_surface/su_boxes.cpp',
         '../operations/paired_panels.py')
FLOORS = (*surface.FLOORS, 1080, 1100, 1120, 1130, 1150)
COLUMNS = surface.COLUMNS
DTYPES = dict(loc=np.uint32, slots=np.uint32, counts=np.int16, route=np.int32,
              n_high=np.uint16, n_upper=np.uint16, score=np.int32, weak=np.int16,
              radius=np.uint16, strict_width=np.uint16)

# Only this surface's scratch directory receives the compiled rectangle kernel.
_kernel_env = dict(vars(surface_boxes), ROOT=SCRATCH / 'kernel')
_build_kernel = ix.bind(surface_boxes.kernel.__wrapped__, _kernel_env)


@lru_cache(maxsize=1)
def kernel():
    _kernel_env['ROOT'].mkdir(parents=True, exist_ok=True)
    return _build_kernel()


_kernel_env['kernel'] = kernel
rect = SimpleNamespace(kernel=kernel, boxes=ix.bind(surface_boxes.boxes, _kernel_env),
                       split=surface_boxes.split, high_codes=surface_boxes.high_codes)
finite = surface.finite


def simple(lo, hi):
    choice = surface.simple(lo, hi)
    # The midpoint can round to the open endpoint for adjacent FP64 cuts.
    return choice if lo < choice <= hi else hi


def position(r, z, line, u, t):
    axes = r.grid[2]
    ui = int(np.searchsorted(axes[h.CP], u, side='left'))
    ti = int(np.searchsorted(axes[h.RISK[z]], t, side='left'))
    if ui == len(axes[h.CP]) or ti == len(axes[h.RISK[z]]):
        return -1
    axis = z * len(axes[h.CP]) + ui
    a0, b0 = r.axis_bounds[axis:axis + 2]
    left, right = np.searchsorted(r.line[a0:b0], [line, line + 1]) + a0
    i = left + np.searchsorted(r.state[left:right], ti)
    return int(i) if i < right and r.state[i] == ti else -1


_ranges_env = dict(vars(surface), h=h, pp=pp, rect=rect, FLOORS=FLOORS, position=position, simple=simple)
rectangles = ix.bind(surface.rectangles, _ranges_env)
identities = ix.bind(surface.identities, _ranges_env)


def spec(grid=None):
    if grid is None:
        grid = scan.open_grid()
    return dict(sources={f: hashfile(h.HERE / f) for f in FILES}, boxes=rect.kernel()[1],
                parent=hashfile(grid[0] / 'accepted.json'), index=ix.check(grid),
                paired={d: hashfile(run_dir(a.joint.tag(d)) / 'accepted.json') for d in DS},
                points={d: hashfile(points.DEST / d / 'accepted.json') for d in DS},
                prior={d: hashfile(h.ROOT / 'overlap' / d / 'accepted.json') for d in DS},
                floors=list(FLOORS), columns={k: np.dtype(v).str for k, v in DTYPES.items()})


def check_layout(arrays, n):
    tails = dict(loc=(5,), slots=(len(DS),), counts=(len(DS), len(pp.FIELDS)))
    require(all(value.shape == (n, *tails.get(k, ())) and value.dtype == DTYPES[k]
                for k, value in arrays.items()), 'P44 range array layout')


def read(fields=COLUMNS):
    """Authenticate selected aligned arrays and return them as read-only NPY maps."""
    receipt = h.load(ROOT / 'accepted.json')
    require(receipt['spec'] == spec() and set(receipt['files']) == set(COLUMNS), 'P44 range sources')
    arrays = ix.draw.reopen(ROOT, {k: receipt['files'][k] for k in fields})
    check_layout(arrays, receipt['summary']['positions'])
    return receipt, arrays


def checked_array(temp, path, values, verify):
    if not verify and not path.exists():
        return ix.write_array(temp, path, values, False)
    present = np.load(path, mmap_mode='r', allow_pickle=False)
    require(present.shape == values.shape and present.dtype == values.dtype
            and present.flags.c_contiguous, 'P44 range array layout ' + path.name)
    for q in a.blocks(len(values)):
        require(np.array_equal(present[q], values[q]), 'P44 range array drift ' + path.name)
    return hashfile(path)


def bounds(r, z):
    first = z * len(r.uaxis)
    return r.axis_bounds[first:first + len(r.uaxis) + 1]


def rectangle_rows(r):
    for z, risk in enumerate(h.RISK):
        limits = bounds(r, z)
        p, q = limits[0], limits[-1]
        for line in range(len(h.LINES)):
            ids = p + np.flatnonzero(r.line[p:q] == line)
            yield from rectangles(r, z, line, ids)
        print('boxes', risk, int(q - p), flush=True)


def ranges(verify):
    grid = scan.open_grid()
    settings = spec(grid)
    r = a.population(grid)
    for d in DS:
        row, tables = points.check(d)
        require(row['design']['points'] == r.n, 'verified P44 native rows')
        del tables
    r.route, r.n_high, r.n_upper = identities(r)
    require(int(r.radius.max()) < 2**16 and int(r.robust.max()) < 2**16, 'P44 risk-axis span width')
    stored = dict(loc=r.loc, slots=r.slots, counts=r.counts, route=r.route,
                  n_high=r.n_high, n_upper=r.n_upper, score=r.shared, weak=r.weak,
                  radius=r.radius.astype(np.uint16), strict_width=r.robust.astype(np.uint16))
    require(tuple(stored) == COLUMNS, 'P44 range export')
    check_layout(stored, r.n)
    print('range array bytes', sum(v.nbytes for v in stored.values()), flush=True)
    with TemporaryDirectory(dir=SCRATCH, prefix='arrays-') as folder:
        refs = {k: checked_array(Path(folder), ROOT / (k + '.npy'), v, verify)
                for k, v in stored.items()}
    tables = {}
    pp.public(OUT, 'rectangles', rectangle_rows(r), verify, tables)
    pp.public(OUT, 'overlap', r.prior, verify, tables)
    require(spec() == settings, 'P44 range sources changed')
    row = dict(spec=settings, files=refs, tables=tables, sources=r.sources, summary=r.summary(r.pos),
               routes=int(r.route.max()) + 1, strict_routes=len(np.unique(r.route[r.weak > 1000])))
    h.s.rs.fixed(ROOT / 'accepted.json', row, verify)
    print('accepted ranges', verify, row['summary'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    h.install()
    if not args.verify:
        ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ranges(args.verify)
