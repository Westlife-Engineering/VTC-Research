"""Compare every historical lane of a zero-beta P62 tile with signed P57."""
from argparse import ArgumentParser
import os

import tp_grid as u
from ua_probe import compare, lane


def prior_count(risk):
    return u.WIDTH * len(u.HISTORY_LINES) * u.STATE_COUNT if risk in u.PRIORS else 0


def cube_count(risk):
    return 0


def cube_proofs():
    return {}


class Witness:
    def __init__(self, prior, cube):
        self.prior = prior['P57']
        self.key = None
        self.matches = self.cube_matches = 0

    def __call__(self, key, level, axis, row):
        if key not in u.PRIORS:
            return
        _, old = u.PRIORS[key]
        if self.key != key:
            self.old = u.historical.read(self.prior, (old, 0, u.p57.WIDTH))
            u.require(u.mixture.same_bits(axis, self.prior[2][old]), f'P62 historical coordinates {key}')
            self.key = key
        prev = u.HISTORY_MASKS[level]
        for line, old_line in u.HISTORY_LINES:
            now = lane(row, level, line, len(axis), len(u.LINES), level)
            before = lane(self.old, prev, old_line, len(axis), len(u.p57.LINES), 0)
            compare(now, before, f'P62 {key}/P57/{old}/CP31={u.CP31[level]}/line={line}', exact=True)
            self.matches += len(axis)


def smoke(all_shared):
    common = tuple(u.PRIORS) if all_shared else (next(iter(u.PRIORS)), tuple(u.PRIORS)[-1])
    sample = (*common, u.RISK[0], u.RISK[-1])
    prior = u.histories()
    data = u.prepare(prior, sample)
    guard = Witness(prior, {})
    for j, risk in enumerate(sample):
        for level, axis, row, calls in u.sample_cells(data, sample, j, range(u.WIDTH)):
            guard(risk, level, axis, row)
            print('P62 smoke', risk, level, len(axis), len(row['state']), calls, flush=True)
    u.require(guard.matches == sum(map(prior_count, common)), 'P62 bounded comparison coverage')
    print('P62 smoke positions matched', guard.matches, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--all-shared', action='store_true')
    args = parser.parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P62 CPU only')
    smoke(args.all_shared)
