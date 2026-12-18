"""Verify P47's shared CP31 lanes and two independent P40 CP30 gates."""
from argparse import ArgumentParser
import os
import sys
import time

import numpy as np

import du_grid as u
from ua_probe import POINT, compare, lane

P40 = 'all-action-cube'
CUBE_CASES = (('MS0297', 1.2, .36), ('MS0297', 1.25, .36))
CUBE_FIELDS = ('decisions', 'conditions', 'raw', 'full')
POINT_READINGS = tuple(key for key in POINT if key.endswith(('_counts', '_rank', '_minimum')))


def prior_count(risk):
    cuts = (cut for cut in u.CP31 if risk not in u.TAILS or cut in u.mixture.LEVELS)
    return sum(1 for _ in cuts) * len(u.HISTORY_LINES)


def cube_count(risk):
    return sum(name == risk for name, _, _ in CUBE_CASES) * len(u.LINES)


def cube_proofs():
    """Authenticate each registered P40 gate and retain its eight projected positions."""
    sys.path.insert(0, str(u.EXT / 'full_cube'))
    import fc_run as fc

    base = u.run_dir(P40)
    grid = base, u.load(base / 'accepted.json')
    inputs = u.load(base / 'inputs.json')
    lock = u.load(fc.LOCK)
    u.require(grid[1]['stamp'] == inputs['stamp'] == lock['stamp'] == u.digest(lock['definition'])
              and grid[1]['run'] == inputs['run'] == base.name
              and grid[1]['inputs'] == u.hashfile(base / 'inputs.json')
              and inputs['config'] == u.hashfile(base / 'config.json')
              and tuple(fc.FIELDS) == u.FIELDS, 'accepted P40 input binding')
    endpoints = np.asarray([[fc.f.ENDPOINT[arm] for arm in triple] for triple in u.TRIPLES],
                           dtype=np.uint16)
    positions = fc.scan.positions(endpoints)
    checked = {}
    for name, cut, cp in CUBE_CASES:
        gate = fc.GATES.index((fc.f.RISKS.index(name), cut, cp), 72)
        u.require(fc.key(gate) == dict(gate=gate, risk=name, t=cut, u=cp, cp='CP30'),
                  'P40 CP30 gate labels')
        row = fc.read(grid, gate, (*CUBE_FIELDS, *POINT_READINGS))
        decisions = row['decisions'][positions]
        raw = np.searchsorted(row['raw'], positions)
        full = np.searchsorted(row['full'], positions)
        proofs = []
        for i, pos in enumerate(positions):
            raw_hit = raw[i] < len(row['raw']) and row['raw'][raw[i]] == pos
            full_hit = full[i] < len(row['full']) and row['full'][full[i]] == pos
            cond = row['conditions'][raw[i]] if raw_hit else np.uint16(0)
            u.require(raw_hit == ((int(decisions[i]) & u.h.ev.FULL) == u.h.ev.FULL)
                      and full_hit == bool(cond & 128), f'P40 flags {name} {cut} {i}')
            readings = {key: row[key][full[i]].copy() for key in POINT_READINGS} if full_hit else {}
            proofs.append(dict(decisions=decisions[i], conditions=cond, **readings))
        checked.setdefault((name, cp), []).append((cut, proofs))
        del row
    return checked


class Witness:
    def __init__(self, prior, cube):
        self.original, self.tails = prior
        self.cube = cube
        self.matches = 0
        self.cube_matches = 0
        self.job = None
        self.old = None

    def check_prior(self, name, u_index, cp, axis, row):
        if name in u.TAILS:
            prior = self.tails
            if cp not in u.mixture.LEVELS:
                return
            old_u = u.mixture.LEVELS.index(cp)
            first, end = 0, u.mixture.WIDTH
            reader = u.weighted.read
            u.require(prior[2]['CP31'][old_u] == cp, f'P39 CP31 coordinate {name} {cp}')
        else:
            prior = self.original
            old_u = int(np.searchsorted(prior[2]['CP31'], cp))
            first = old_u // u.h.BATCH * u.h.BATCH
            end = min(first + u.h.BATCH, len(prior[2]['CP31']))
            reader = u.surface.read
            u.require(old_u < end, f'P34 CP31 coordinate {name} {cp}')
        u.require(u.mixture.same_bits(axis, prior[2][name]), f'historical risk axis {name}')
        job = name, first, end
        if self.job != job:
            self.old = reader(prior, job)
            self.job = job
        for history, current in u.HISTORY_LINES:
            new = lane(row, u_index, current, len(axis), len(u.LINES), u_index)
            old = lane(self.old, old_u, history, len(axis), len(u.h.LINES), first)
            compare(new, old, f'{name} CP31={cp} {u.TRIPLES[current]}')
            self.matches += 1

    def check_cube(self, name, u_index, cp, axis, row):
        for cut, proofs in self.cube.get((name, cp), ()):
            state = int(np.searchsorted(axis, cut))
            for i, old in enumerate(proofs):
                current = lane(row, u_index, i, len(axis), len(u.LINES), u_index)
                run = int(np.searchsorted(current['change'], state, side='right') - 1)
                point = int(np.searchsorted(current['state'], state))
                full = point < len(current['state']) and current['state'][point] == state
                u.require(full == bool(old['conditions'] & 128), f'P40 full cell {name} {cut} {i}')
                new = {key: current[key][point if key in POINT_READINGS else run] for key in old}
                compare(new, old, f'P40 {name} {cut} CP30={cp} {u.TRIPLES[i]}')
                self.cube_matches += 1

    def __call__(self, name, u_index, axis, row):
        spec = u.MASKS[u_index]
        if spec.kind == 'CP31':
            self.check_prior(name, u_index, spec.a, axis, row)
        if spec.kind == 'CP30':
            self.check_cube(name, u_index, spec.c, axis, row)


def smoke(include_cube):
    start = time.monotonic()
    prior = u.histories()
    data = u.prepare(prior)
    print('P47 inputs', round(time.monotonic() - start, 2), flush=True)
    cube = cube_proofs() if include_cube else {}
    cases = (('MS0297', (3, 12, 16)), ('TM0148', (4, 17)))
    for risk, chosen in cases:
        guard = Witness(prior, cube)
        for i, axis, cell, work in u.mask_cells(data, u.RISKS_BY_ID[risk], chosen):
            guard(risk, i, axis, cell)
            print('P47 slice', risk, i, len(axis), len(cell['state']), work,
                  round(time.monotonic() - start, 2), flush=True)
        u.require(guard.matches == len(u.HISTORY_LINES)
                  and guard.cube_matches == (cube_count(risk) if include_cube else 0),
                  f'P47 smoke coverage {risk}')
        print('P47 witnesses', risk, guard.matches, guard.cube_matches, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cube', action='store_true')
    args = parser.parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    smoke(args.cube)
