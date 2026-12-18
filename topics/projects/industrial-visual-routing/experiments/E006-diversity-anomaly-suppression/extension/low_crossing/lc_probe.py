"""Check every P45-shared lane and run a bounded signed-data CPU probe."""
from argparse import ArgumentParser
import os
import time

import lc_grid as u
from ua_probe import compare, lane

OVERLAP = len(u.HISTORY_LINES) * u.WIDTH
u.require(OVERLAP * len(u.upper.RISK) == 960, 'P49 overlap cardinality')


def prior_count(risk):
    return OVERLAP if risk in u.upper.RISK else 0


class Witness:
    """Compare full risk-state lanes against the sealed original P45 tile."""

    def __init__(self, p45):
        self.p45 = p45
        self.matches = 0
        self.job = None
        self.old = None

    def __call__(self, risk, level, axis, row):
        if risk not in u.upper.RISK:
            return
        u.require(u.upper.mixture.same_bits(axis, self.p45[2][risk])
                  and self.p45[2][u.CP][level] == u.LEVELS[level], f'P45/P49 coordinates {risk} {level}')
        job = risk, 0, u.WIDTH
        if self.job != job:
            self.old = u.upper_scan.read(self.p45, job)
            self.job = job
        for history, current in u.HISTORY_LINES:
            new = lane(row, level, current, len(axis), len(u.LINES), level)
            old = lane(self.old, level, history, len(axis), len(u.upper.LINES), 0)
            compare(new, old, f'P45/P49 {risk} CP31={u.LEVELS[level]} {u.TRIPLES[current]}')
            self.matches += 1


def smoke():
    start = time.monotonic()
    histories = u.histories()
    data = u.prepare(histories)
    print('P49 accepted inputs', round(time.monotonic() - start, 2), flush=True)
    for risk, cut in (('MS0297', .435), ('TM0148', .435696935861624)):
        guard = Witness(histories[-1])
        chosen = (u.LEVELS.index(cut),)
        for level, axis, row, calls in u.mask_cells(data, u.RISKS_BY_ID[risk], chosen):
            guard(risk, level, axis, row)
            counts = row['counts'][0]
            print('P49 sample', risk, cut, len(axis), guard.matches, calls,
                  'deployable full', int(counts[:len(u.DEPLOYABLE_LINES), -3].sum()),
                  'diagnostic full', int(counts[len(u.DEPLOYABLE_LINES):, -3].sum()),
                  'seconds', round(time.monotonic() - start, 2), flush=True)
        u.require(guard.matches == len(u.HISTORY_LINES), f'P49 probe coverage {risk}')


if __name__ == '__main__':
    ArgumentParser(description=__doc__).parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    smoke()
