"""Check fixed-upper P58 coordinates against signed P53 native tiles."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import lk_grid as u
from ua_probe import POINT, lane


@dataclass(frozen=True)
class Overlap:
    line: int
    cut: float
    signal: str
    old_mask: int
    old_line: int
    old_state: int


def low_action(cut, reverse=False):
    rule = ('CP31', cut, u.base.LOWER[1], 'ge' if reverse else 'lt')
    return u.normal.LOWER[len(u.normal.FIXED) + u.normal.GATES.index(rule)]


@lru_cache(maxsize=1)
def overlaps(key):
    if key != u.RISK[0]:
        return ()
    out = []
    for (signal, t) in u.PRIMARY:
        old_state = int(np.flatnonzero(u.normal.AXIS == t).item())

        def add(kind, cut, high_cut, low):
            line = u.DIRECTIONS.index(((signal, t), 0, kind))
            old_mask = u.normal.CP31.index(high_cut)
            old_line = u.normal.TRIPLES.index((low, u.base.UPPER[0], u.BACKGROUNDS[0]))
            out.append(Overlap(line, cut, signal, old_mask, old_line, old_state))

        for cut in u.normal.CP31:
            add('LR', cut, cut, u.base.LOWER[0])
            add('FO', cut, cut, u.base.LOWER[1])
            add('low_fixed', cut, cut, low_action(u.CENTER))
        for cut in (.40, u.CENTER):
            add('linked', cut, cut, low_action(cut))
            add('reverse', cut, cut, low_action(cut, reverse=True))
        for cut in (.35, .40, u.CENTER, .50):
            add('high_fixed', cut, u.CENTER, low_action(cut))
    u.require(len(out) == len(set(out)) == 192, 'P58 P53 shared gate inventory')
    return tuple(sorted(out, key=lambda x: (x.signal, x.line, x.cut)))


def prior_count(key):
    return len(overlaps(key))


def cube_count(key):
    return 0


def cube_proofs():
    return {}


def state_at(axis, cut):
    """Map a numeric threshold to the identical >= split on the observed CP31 axis."""
    u.require(axis.ndim == 1 and len(axis) == u.STATE_COUNT and np.isposinf(axis[-1]), 'P58 CP31 axis')
    return int(np.searchsorted(axis, cut))


def check_point(new, state, old, old_state, scope):
    a = np.searchsorted(new['change'], state, side='right') - 1
    b = np.searchsorted(old['change'], old_state, side='right') - 1
    u.require(a >= 0 and b >= 0 and all(new[key][a] == old[key][b]
              for key in ('decisions', 'conditions')), f'P53 decisions and conditions {scope}')
    i = np.flatnonzero(new['state'] == state)
    j = np.flatnonzero(old['state'] == old_state)
    u.require(len(i) == len(j) <= 1, f'P53 complete support {scope}')
    for key in POINT[1:]:
        x, y = new[key][i], old[key][j]
        equal = np.allclose(x, y, rtol=0, atol=u.g.TOL) if key.endswith(('_rank', '_minimum')) else np.array_equal(x, y)
        u.require(x.dtype == y.dtype and x.shape == y.shape and equal, f'P53 {key} {scope}')


class Witness:
    def __init__(self, prior, cube):
        self.source = prior
        self.matches = self.cube_matches = 0

    def __call__(self, key, level, axis, row):
        u.require(key == u.RISK[0] and level == 0 and len(axis) == u.STATE_COUNT, 'P58 native coordinates')
        for ph, d in u.SPLITS:
            suffix = f'{ph}-{d}'
            cp = self.source[2][f'CP31-{suffix}']
            actual = self.source[2][f'masks-{suffix}']
            cuts = np.asarray(u.normal.CP31)
            mapped = np.asarray([axis[state_at(axis, cut)] for cut in cuts])
            u.require(np.array_equal(actual, cp[:, None] >= cuts)
                      and np.array_equal(actual, cp[:, None] >= mapped), f'P58 P53 CP31 predicate {suffix}')
        signal, older = None, None
        for item in overlaps(key):
            if item.signal != signal:
                signal = item.signal
                older = u.p53.read(self.source, (signal, 0, u.normal.WIDTH))
            state = state_at(axis, item.cut)
            new = lane(row, 0, item.line, len(axis), len(u.TRIPLES), 0)
            old = lane(older, item.old_mask, item.old_line, u.normal.STATE_COUNT, len(u.normal.TRIPLES), 0)
            check_point(new, state, old, item.old_state, f'{signal}/{item.line}/{item.cut}')
            self.matches += 1
