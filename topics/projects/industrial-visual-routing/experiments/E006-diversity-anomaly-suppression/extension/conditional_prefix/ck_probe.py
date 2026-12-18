"""Compare P59 coordinates to the signed P55 and P56 native points."""
from functools import lru_cache
from collections import defaultdict
from typing import NamedTuple
import sys

import numpy as np

import ck_grid as u
from ua_probe import POINT, RUN, lane

sys.path[:0] = [str(u.EXT / name) for name in ('joint_switch', 'policy_range')]
import js_index
import pr_index

HISTORIES = {'P56': pr_index, 'P55': js_index}
FIXED = ((0, 0, 1), (0, 14, 0), (1, 0, 0), (1, 14, 1))


class Gate(NamedTuple):
    line: int
    state: int
    risk: str
    mask: int
    old_line: int
    cut: float


@lru_cache(maxsize=None)
def overlaps(key):
    """Keep each signed occurrence, including both representations of fixed FR and FO."""
    k = u.RISKS_BY_ID[key] + 1
    out = {name: [] for name in HISTORIES}
    for i, (risk, cut, cp, low_id) in enumerate(u.SETTINGS):
        mask = u.CP31.index(cp)
        if low_id == 88:
            if k != 96:
                continue
            source, index = 'P55', js_index
            rules = (*FIXED, (1, 2, 29))
            high = index.u.cc.UPPER
        else:
            source, index = 'P56', pr_index
            rules = (*FIXED, *((int(op == 'lt'), h, j + 2)
                               for j, (prefix, h, op) in enumerate(index.u.OPS) if prefix == k))
            high = index.u.UPPER
        for side, h, arm in rules:
            old = (u.ns.LOWER[low_id], high[arm], u.BACKGROUND)
            line = index.u.TRIPLES.index(old)
            out[source].append(Gate(2 * i + side, h, risk, mask, line, cut))
    return {name: tuple(gates) for name, gates in out.items()}


def prior_count(key):
    return len(overlaps(key)['P56'])


def cube_count(key):
    return len(overlaps(key)['P55'])


def historical_state(source, gate, axes):
    axis = axes[gate.risk]
    i = int(np.searchsorted(axis, gate.cut, side='left'))
    u.require(i < len(axis), f'P59 {source} threshold domain {gate.risk}')
    if source == 'P55':
        u.require(axis[i] == gate.cut, 'P59 P55 exact retained threshold')
    return i


def check_gates(grids):
    """Verify old risk and concentration predicates on every image in both phases."""
    reference = u.histories()[2]
    for source, index in HISTORIES.items():
        grid = grids[source]
        u.require(u.load(grid[0] / 'inputs.json')['datasets']
                  == u.load(u.histories()[0] / 'inputs.json')['datasets'], f'P59 {source} cohorts')
        axes = grid[2]
        matches = dict.fromkeys(gate for key in u.RISK for gate in overlaps(key)[source])
        for gate in matches:
            state = historical_state(source, gate, axes)
            for phase, dataset in u.SPLITS:
                suffix = f'-{phase}-{dataset}'
                cp = reference['CP31' + suffix]
                current = reference[gate.risk + suffix] < gate.cut
                earlier = axes[gate.risk + suffix] < axes[gate.risk][state]
                u.require(u.mixture.same_bits(cp, axes['CP31' + suffix])
                          and np.array_equal(cp >= index.u.CP31[gate.mask], axes['masks' + suffix][:, gate.mask])
                          and np.array_equal(current, earlier), f'P59 {source} native gates {gate.risk}')
    j = js_index.u.cc
    u.require(j.GATES[29 - 2][0::2] == ('swap_96', 'lt') and np.ceil(j.policy()[0][29 - 2]) == 2,
              'P59 P55 signed integer gate')


def signed_grids():
    return {source: index.scan.open_grid() for source, index in HISTORIES.items()}


def snapshot(row, level, line, state, width, lines, first_level=0):
    part = lane(row, level, line, width, lines, first_level)
    run = int(np.searchsorted(part['change'], state, side='right') - 1)
    ids = np.flatnonzero(part['state'] == state)
    u.require(len(ids) <= 1 and run >= 0, 'P59 exact point coordinates')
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
    """Extract small historical point snapshots once before forking scan workers."""
    grids = signed_grids() if grids is None else grids
    check_gates(grids)
    proofs = {}
    for source, index in HISTORIES.items():
        original = grids[source]
        axes = original[2]
        groups = defaultdict(set)
        for key in keys:
            for gate in overlaps(key)[source]:
                groups[gate.risk].add((gate.mask, gate.old_line, historical_state(source, gate, axes)))
        for risk, coordinates in groups.items():
            width = len(axes[risk])
            old = index.scan.read(original, (risk, 0, index.u.WIDTH))
            for mask, line, state in coordinates:
                proofs[source, risk, mask, line, state] = snapshot(
                    old, mask, line, state, width, len(index.ACTIONS))
    return grids, proofs


class Witness:
    def __init__(self, prior, cube):
        self.grids, self.proofs = cube
        self.matches = self.cube_matches = 0

    def __call__(self, key, level, axis, row):
        u.require(level == 0 and np.array_equal(axis, u.AXIS), 'P59 integer axis and constant mask')
        for source, gates in overlaps(key).items():
            for gate in gates:
                state = historical_state(source, gate, self.grids[source][2])
                before = self.proofs[source, gate.risk, gate.mask, gate.old_line, state]
                now = snapshot(row, level, gate.line, gate.state, len(axis), len(u.TRIPLES))
                compare(now, before, f'P59 {source} {key}/{gate.line}/{gate.state}')
                if source == 'P56':
                    self.matches += 1
                else:
                    self.cube_matches += 1
