"""Authenticate and check every P32 original decision and complete point on shared lanes."""
from argparse import ArgumentParser
from collections import Counter
import os
import time

import numpy as np

import sm_grid as u
from ua_probe import POINT, compare, lane

READOUTS = POINT
DECISION_FIELDS = ('joint_first', 'joint_values')
REQUIRED = ('line', 'counts', 'segments', *DECISION_FIELDS, *READOUTS)
CONDITION_NAMES = u.FIELDS[4:]


def prior_count(risk):
    return u.WIDTH * len(u.HISTORY_LINES) if risk in u.h.RISK else 0


def encode_decisions(values):
    """P32 stored the three panel masks and the 24 joint control bits in separate columns."""
    u.require(values.ndim == 2 and values.shape[1] == 4 and values.dtype == np.uint32
              and np.all(values[:, :3] <= u.p.ALL) and np.all(values[:, 3] <= u.h.ev.FULL),
              'P32 decision bit layout')
    values = values.astype(np.uint64)
    return values[:, 3] | (values[:, 0] << 24) | (values[:, 1] << 36) | (values[:, 2] << 48)


def compare_decisions(actual, previous_starts, previous_values, size, scope):
    """Check every state via the union of both piecewise-constant run boundaries."""
    current_starts = actual['change']
    for starts in (current_starts, previous_starts):
        u.require(starts[0] == 0 and starts[-1] < size and np.all(starts[1:] > starts[:-1]),
                  f'{scope} decision run coverage')
    starts = np.union1d(current_starts, previous_starts)
    current = np.searchsorted(current_starts, starts, side='right') - 1
    previous = np.searchsorted(previous_starts, starts, side='right') - 1
    expected = encode_decisions(previous_values)[previous]
    u.require(np.array_equal(actual['decisions'][current], expected), f'{scope} joint decision bits')


def compare_conditions(actual, old_segments, bit_panels, size, scope):
    """Check all ten native outcome flags using P32's closed original intervals."""
    expected = np.zeros(size, np.uint16)
    mask = dict(zip(bit_panels, (1 << bit for bit in range(len(bit_panels))), strict=True))
    for _, panel, first, last in old_segments:
        if panel in mask:
            expected[first:int(last) + 1] |= mask[panel]
    widths = np.diff(actual['change'], append=size)
    u.require(np.array_equal(np.repeat(actual['conditions'], widths), expected),
              f'{scope} outcome flags')
    return expected


class Witness:
    def __init__(self, data=None, historical=None):
        self.stage, self.source = u.p32_sources() if historical is None else historical
        self.data = data
        self.matches = Counter(lanes=0, states=0, complete=0)
        self.labels = u.labels()
        self.panel = [self.stage.PANEL.index(field) for field in u.FIELDS]
        self.bit_panels = self.panel[4:]
        self.chunks = [(a, b, [(old - a, current) for old, current in u.HISTORY_LINES if a <= old < b])
                       for a, b in self.stage.CHUNKS]
        self.chunks = [(a, b, lines) for a, b, lines in self.chunks if lines]

    def __call__(self, risk, level, axis, row):
        name = u.prior_name(risk, level)
        if name is None:
            return
        stage = self.stage
        folder, receipt, _, old_axes, _ = stage.signal_source(self.source, name)
        size = len(axis)
        u.require(u.mixture.same_bits(axis, old_axes['joint']), f'{name} FP64 risk axis')
        if self.data is not None:
            for ph, d in u.SPLITS:
                split = f'{ph}-{d}'
                u.require(u.mixture.same_bits(old_axes[split], self.data.risk[ph, d][u.RISKS_BY_ID[risk]])
                          and np.array_equal(old_axes[f'{split}-concentrated'],
                                             self.data.masks[ph, d][:, level]),
                          f'{name} source features {split}')

        for first, stop, lines in self.chunks:
            path, entry = stage.piece_receipt(folder, receipt, first, stop)
            with np.load(path, allow_pickle=False) as archive:
                old = {key: archive[key] for key in REQUIRED}
            for key in DECISION_FIELDS:
                stage.verify_fingerprint(entry['hashes'], key, old[key])

            for local, current in lines:
                scope = f'P32 {name} ACD{first + local + 1:03}/{self.labels[current]["arm"]}'
                actual = lane(row, level, current, size, len(u.LINES), level)
                old_starts = old['joint_first']
                offset = local * size
                a, b = np.searchsorted(old_starts, (offset, offset + size))
                u.require(a < b and old_starts[a] == offset, f'{scope} archived decision lane')
                compare_decisions(actual, old_starts[a:b] - offset, old['joint_values'][a:b], size, scope)
                pick = np.searchsorted(old['segments'][:, 0], (local, local + 1))
                condition = compare_conditions(actual, old['segments'][slice(*pick)],
                                               self.bit_panels, size, scope)
                a, b = np.searchsorted(old['line'], (local, local + 1))
                reading = {key: old[key][a:b] for key in READOUTS}
                u.require(np.array_equal(reading['state'], np.flatnonzero(condition & 128)),
                          f'{scope} complete coordinate coverage')
                compare(dict(counts=actual['counts'], **{key: actual[key] for key in READOUTS}),
                        dict(counts=old['counts'][local, self.panel], **reading), scope)
                self.matches.update(lanes=1, states=size, complete=b - a)


def smoke(risk, levels):
    start = time.monotonic()
    data = u.prepare(u.histories())
    print('P48 signed input arrays', len(u.RISK), u.WIDTH, round(time.monotonic() - start, 2), flush=True)
    witness = Witness(data)
    for level, axis, row, calls in u.mask_cells(data, u.RISKS_BY_ID[risk], levels):
        before = witness.matches.copy()
        witness(risk, level, axis, row)
        delta = witness.matches - before
        expected = len(u.HISTORY_LINES) if risk in u.h.RISK else 0
        u.require(delta['lanes'] == expected and delta['states'] == expected * u.STATE_COUNT,
                  'P48 smoke overlap coverage')
        print('P48 bounded CPU slice', risk, level, len(axis), len(row['state']), dict(delta), calls,
              round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--risk', choices=u.RISK, default='MS0298')
    parser.add_argument('--levels', type=int, nargs='+', default=(0, 76))
    args = parser.parse_args()
    u.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= len(args.levels) <= 3
              and len(args.levels) == len(set(args.levels))
              and all(0 <= j < u.WIDTH for j in args.levels), 'bounded CPU probe')
    smoke(args.risk, args.levels)
