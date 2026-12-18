"""Verify complete common P50/P47 native lanes before accepting each P57 tile."""
import os

import pkb_grid as u
from ua_probe import compare, lane

CUBE_CASES = ()


def prior_count(risk):
    return u.WIDTH * u.STATE_COUNT if risk in u.PRIORS else 0


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


class Witness:
    def __init__(self, prior, cube):
        self.prior = prior
        self.key = None
        self.matches = self.cube_matches = 0

    def __call__(self, key, level, axis, row):
        if key not in u.PRIORS:
            return
        stage, old = u.PRIORS[key]
        source = self.prior[stage]
        module = u.p50 if stage == 'P50' else u.p47
        if self.key != key:
            self.old = module.read(source, (old, 0, module.WIDTH))
            u.require(u.mixture.same_bits(axis, source[2][old]), f'P57 historical coordinates {key}')
            self.key = key
        prev = u.HISTORY_MASKS[level]
        now = lane(row, level, 0, len(axis), len(u.LINES), level)
        before = lane(self.old, prev, 0, len(axis), len(module.LINES), 0)
        compare(now, before, f'P57 {key}/{stage}/{old}/CP31={u.CP31[level]}', exact=True)
        self.matches += len(axis)


def smoke():
    common = next(key for key, (stage, _) in u.PRIORS.items() if stage == 'P50' and key in u.P39)
    sample = ('PKB0001', common, 'TW0612', 'TM0711')
    prior = u.histories()
    data = u.prepare(prior, sample)
    guard = Witness(prior, {})
    for j, risk in enumerate(sample):
        for level, axis, row, calls in u.sample_cells(data, sample, j, (1,)):
            guard(risk, level, axis, row)
            print('P57 smoke', risk, level, len(axis), len(row['state']), calls, flush=True)
    u.require(guard.matches == 3 * u.STATE_COUNT, 'P57 bounded comparison coverage')
    print('P57 smoke positions matched', guard.matches, flush=True)


if __name__ == '__main__':
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P57 CPU only')
    smoke()
