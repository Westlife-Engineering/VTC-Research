"""Compare every P61 overlap to the signed P57 native point."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

import ppfx_grid as u
import pkb_index
from ua_probe import POINT, RUN, lane

HISTORIES = {'P57': pkb_index}
FIXED = ((0, 14, 0), (1, 0, 0))


class Gate(NamedTuple):
    line: int
    state: int
    risk: str
    mask: int
    old_line: int
    cut: float


@lru_cache(maxsize=None)
def overlaps(key):
    """Keep both representations of fixed FR and all shared dynamic gates."""
    k = u.RISKS_BY_ID[key] + 1
    old = pkb_index.u
    gates = []
    for i, (risk, cut, cp, low_id) in enumerate(u.SETTINGS):
        rules = (*FIXED, *((int(op == 'lt'), h, j + 2)
                           for j, (prefix, h, op) in enumerate(old.policy.OPS) if prefix == k))
        for side, h, arm in rules:
            triple = (u.ns.LOWER[low_id], old.policy.UPPER[arm], u.BACKGROUND)
            if triple in old.TRIPLES:
                line = old.TRIPLES.index(triple)
                gates.append(Gate(2 * i + side, h, risk, old.CP31.index(cp), line, cut))
    return {'P57': tuple(gates)}


def prior_count(key):
    return len(overlaps(key)['P57'])


def cube_count(key):
    return 0


def historical_state(source, gate, axes):
    axis = axes[gate.risk]
    i = int(np.searchsorted(axis, gate.cut, side='left'))
    u.require(i < len(axis), f'P61 {source} threshold domain {gate.risk}')
    return i


def check_gates(grid):
    """Verify CP31 gates and the equivalent risk threshold on both phases."""
    axes = grid[2]
    original = u.signed_axes()
    index = pkb_index.u
    u.require(index.policy.OPS[:2] == ((96, 3, 'ge'), (180, 4, 'ge')), 'P61 signed dynamic gates')
    for signal, threshold, cut, low_id in u.SETTINGS:
        mask = index.CP31.index(cut)
        i = historical_state('P57', Gate(0, 0, signal, mask, 0, threshold), axes)
        for phase, dataset in u.SPLITS:
            suffix = f'-{phase}-{dataset}'
            cp = original['CP31' + suffix]
            z = original[signal + suffix]
            u.require(u.mixture.same_bits(z, axes[signal + suffix])
                      and u.mixture.same_bits(cp, axes['CP31' + suffix])
                      and np.array_equal(z < threshold, axes[signal + suffix] < axes[signal][i])
                      and np.array_equal(cp >= cut, axes['masks' + suffix][:, mask]),
                      f'P61 P57 native gates {signal} {threshold} {cut} {low_id}{suffix}')


def signed_grids():
    return {'P57': u.histories()}


def snapshot(row, level, line, state, width, lines, first_level=0):
    part = lane(row, level, line, width, lines, first_level)
    run = int(np.searchsorted(part['change'], state, side='right') - 1)
    ids = np.flatnonzero(part['state'] == state)
    u.require(len(ids) <= 1 and run >= 0, 'P61 exact point coordinates')
    return {**{name: part[name][run] for name in RUN if name != 'change'},
            **{name: part[name][ids] for name in POINT[1:]}}


def compare(now, before, scope):
    for name, actual in now.items():
        expected = before[name]
        same = (np.allclose(actual, expected, rtol=0, atol=u.mixture.g.TOL)
                if name.endswith(('_rank', '_minimum')) else np.array_equal(actual, expected))
        u.require(actual.dtype == expected.dtype and actual.shape == expected.shape and same,
                  f'{scope} {name}')


def cube_proofs(grids=None, keys=u.RISK):
    """Extract each unique historical native point once for all prefix workers."""
    original = signed_grids()['P57'] if grids is None else grids['P57']
    check_gates(original)
    axes = original[2]
    width = len(axes[u.SIGNAL])
    old = pkb_index.scan.read(original, (u.SIGNAL, 0, pkb_index.u.WIDTH))
    coordinates = {(gate.mask, gate.old_line, historical_state('P57', gate, axes))
                   for key in keys for gate in overlaps(key)['P57']}
    proofs = {(mask, line, state): snapshot(old, mask, line, state, width, len(pkb_index.ACTIONS))
              for mask, line, state in coordinates}
    return axes, proofs


class Witness:
    def __init__(self, prior, cube):
        self.axes, self.proofs = cube
        self.matches = self.cube_matches = 0

    def __call__(self, key, level, axis, row):
        u.require(level == 0 and np.array_equal(axis, u.AXIS), 'P61 integer axis and constant mask')
        for gate in overlaps(key)['P57']:
            state = historical_state('P57', gate, self.axes)
            before = self.proofs[gate.mask, gate.old_line, state]
            now = snapshot(row, level, gate.line, gate.state, len(axis), len(u.TRIPLES))
            compare(now, before, f'P61 P57 {key}/{gate.line}/{gate.state}')
            self.matches += 1
