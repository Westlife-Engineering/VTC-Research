"""Check overlap with P39/P34 on every shared lane, and with two signed P40 cells."""
from argparse import ArgumentParser
import sys
import time

import numpy as np

import ua_grid as u

POINT = ('state', 'drop_fp', 'drop_both',
         *(d + suffix for d in u.DS for suffix in ('_counts', '_rank')),
         *(d + '_minimum' for d in (u.V, u.M)))
RUN = ('change', 'conditions', 'decisions')
CUBE_ACTION = ('X_RO_2_LR', 'X_OO_16_ZO', 'A5_side_3')
CUBE_CASES = (('MS0297', 1.2, .435), ('MS0297', 1.25, .435))
OVERLAP = len(u.HISTORY_LINES) * u.WIDTH


def lane(row, level, line, states, height, first_level):
    """Extract a lane's run starts and points in local risk-state coordinates."""
    start = ((level - first_level) * height + line) * states
    a, b = np.searchsorted(row['change'], (start, start + states))
    require = u.require
    require(a < b and row['change'][a] == start, 'lane run coverage')
    x, y = np.searchsorted(row['u'], (level, level + 1))
    i, j = x + np.searchsorted(row['line'][x:y], (line, line + 1))
    return dict(counts=row['counts'][level - first_level, line],
                change=row['change'][a:b] - start, conditions=row['conditions'][a:b],
                decisions=row['decisions'][a:b], **{key: row[key][i:j] for key in POINT})


def compare(new, old, scope, *, exact=False):
    u.require(new.keys() == old.keys(), f'{scope} schema')
    for key, actual in new.items():
        expected = old[key]
        same = (actual.shape == expected.shape and actual.dtype == expected.dtype)
        if same and not exact and key.endswith(('_rank', '_minimum')):
            same = np.allclose(actual, expected, atol=u.g.TOL, rtol=0)
        elif same:
            same = u.mixture.same_bits(actual, expected)
        u.require(same, f'{scope} {key}')


def cube_module():
    sys.path.insert(0, str(u.EXT / 'full_cube'))
    import fc_run
    return fc_run


def cube_proofs():
    """Read the two accepted P40 archives, retaining only the registered cells."""
    fc = cube_module()
    root = u.run_dir(fc.PREFIX)
    grid = root, u.load(root / 'accepted.json')
    config = u.load(root / 'inputs.json')
    lock = u.load(fc.LOCK)
    u.require(grid[1]['stamp'] == config['stamp'] == lock['stamp']
              == u.digest(lock['definition']) and grid[1]['run'] == config['run'] == root.name
              and grid[1]['inputs'] == u.hashfile(root / 'inputs.json')
              and config['config'] == u.hashfile(root / 'config.json')
              and tuple(fc.FIELDS) == tuple(u.FIELDS), 'accepted P40 input binding')
    cid = int(fc.scan.positions(np.asarray([[fc.f.ENDPOINT[x] for x in CUBE_ACTION]], np.uint16))[0])
    checked = {}
    for risk, t, c in CUBE_CASES:
        gate = fc.GATES.index((fc.f.RISKS.index(risk), t, c))
        u.require(fc.key(gate) == dict(gate=gate, risk=risk, t=t, u=c, cp=u.CP), 'P40 gate labels')
        row = fc.read(grid, gate)
        raw_index = int(np.searchsorted(row['raw'], cid))
        full_index = int(np.searchsorted(row['full'], cid))
        u.require(raw_index < len(row['raw']) and row['raw'][raw_index] == cid
                  and full_index < len(row['full']) and row['full'][full_index] == cid,
                  'signed P40 probe must have original readings')
        flags = row['conditions'][raw_index]
        u.require(flags & 128, 'signed P40 complete flag')
        checked.setdefault((risk, c), []).append((t, dict(decisions=row['decisions'][cid], conditions=flags,
                                    **{key: row[key][full_index].copy()
                                       for key in POINT if key.endswith(('_counts', '_rank', '_minimum'))})))
        del row
    return checked


class Witness:
    """A tile's historical slices and small additional P40 probes."""

    def __init__(self, histories, cube):
        self.original, self.tails = histories
        self.cube = cube
        self.matches = 0
        self.cube_matches = 0
        self.job = None
        self.old_row = None

    def _reference(self, name, level, cp, axis):
        if name in u.TAILS:
            prior = self.tails
            old_u, first = level, 0
            u.require(prior[2][u.CP][old_u] == cp, 'P39 CP coordinate')
            job = name, first, u.WIDTH
            reader = u.weighted.read
        else:
            prior = self.original
            old_u = int(np.searchsorted(prior[2][u.CP], cp))
            first = old_u // u.h.BATCH * u.h.BATCH
            job = name, first, min(first + u.h.BATCH, len(prior[2][u.CP]))
            reader = u.surface.read
        u.require(u.mixture.same_bits(axis, prior[2][name]), f'{name} historical risk coordinates')
        if self.job != job:
            self.old_row = reader(prior, job)
            self.job = job
        return self.old_row, old_u, first

    def __call__(self, name, level, cp, axis, row):
        old, old_u, first = self._reference(name, level, cp, axis)
        for historic, current in u.HISTORY_LINES:
            a = lane(row, level, current, len(axis), len(u.LINES), level)
            b = lane(old, old_u, historic, len(axis), len(u.h.LINES), first)
            compare(a, b, f'{name} CP31={cp} {u.TRIPLES[current]}', exact=name in u.TAILS)
            self.matches += 1
        for t, old in self.cube.get((name, cp), ()):
            state = int(np.searchsorted(axis, t))
            current = u.TRIPLES.index(CUBE_ACTION)
            new = lane(row, level, current, len(axis), len(u.LINES), level)
            observed = int(np.searchsorted(new['state'], state))
            pos = int(np.searchsorted(new['change'], state, side='right') - 1)
            u.require(observed < len(new['state']) and new['state'][observed] == state,
                      f'P40 complete position {name} {t}')
            selected = {key: new[key][pos if key in RUN else observed] for key in old}
            compare(selected, old, f'P40 {name} {t} {cp}')
            self.cube_matches += 1


def smoke(include_cube):
    """Check small real slices through the native scan without creating run evidence."""
    start = time.monotonic()
    prior = u.histories()
    blocks = u.prepare(prior)
    data = u.inputs(blocks, prior)
    print('P45 prepared', round(time.monotonic() - start, 2), flush=True)
    cube = cube_proofs() if include_cube else {}
    cases = [('TM0148', (.435,)), ('MS0297', (.435,))]
    for name, cuts in cases:
        view, axis = u.arrays(data, u.RISKS_BY_ID[name])
        products = {d: u.Library(view, name, d) for d in u.DS}
        witness = Witness(prior, cube)
        for cp in cuts:
            for library in products.values():
                library.update(cp)
            level = u.LEVELS.index(cp)
            cell = u.reduce_state(products, axis, level)
            witness(name, level, cp, axis, cell)
        print('P45 slice', name, witness.matches, 'P40 cells', witness.cube_matches,
              'complete positions', len(cell['state']), 'elapsed', round(time.monotonic() - start, 2),
              flush=True)


if __name__ == '__main__':
    import os

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cube', action='store_true')
    args = parser.parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    smoke(args.cube)
