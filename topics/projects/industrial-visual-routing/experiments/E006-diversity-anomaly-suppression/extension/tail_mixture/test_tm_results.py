"""Compact P39 export regressions and a bounded signed-data witness."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import tm_results as m


def toy_rows():
    """Two registered CP labels, two actions, four risk states and one missing state."""
    controls = list(m.t.h.ev.GROUPS.values())
    decisions = np.array([[[0, 0, 0, 0], [0, 0, 0, 0]],
                          [[0, 0, 0, 0], [0, 0, 0, 0]]], np.uint64)
    decisions[0, 0, 2:] = np.uint64(controls[2])
    condition = np.array([[[128, 128 | 256, 0, 128 | 256 | 512], [0, 0, 0, 0]],
                          [[0, 0, 0, 0], [0, 0, 128 | 256 | 512, 128]]], np.uint16)
    flags = [(decisions & k) == k for k in (*controls, m.t.h.HOST)]
    flags += [(condition & (1 << k)) != 0 for k in range(10)]
    counts = np.stack([x.sum(axis=2) for x in flags], axis=-1)
    u, line, state = np.where(flags[-3])
    start = np.ones(condition.shape, dtype=bool)
    start[..., 1:] = ((condition[..., 1:] != condition[..., :-1])
                     | (decisions[..., 1:] != decisions[..., :-1]))
    return dict(u=u.astype(np.uint16), line=line.astype(np.uint8), state=state.astype(np.uint16),
                drop_fp=flags[-2][u, line, state], drop_both=flags[-1][u, line, state],
                counts=counts, change=np.flatnonzero(start).astype(np.uint32),
                decisions=decisions[start], conditions=condition[start])


class ExportTest(unittest.TestCase):
    def test_counts_bounds_reverse_and_gaps(self):
        row = toy_rows()
        np.testing.assert_array_equal(m.recount(row, 4, 2, 2), row['counts'])
        loc = m.locate(row, 4, 0, 2, 2)
        cuts = np.array([-2., -.5, .25, np.inf])
        arrays = dict(loc=loc, offsets=np.array([0, 5, 5]), risk_cut_offsets=np.array([0, 4, 8]),
                      risk_cuts=np.r_[cuts, cuts], cp_levels=np.array([0., .35]),
                      cp_bounds=np.array([[-np.inf, .02], [.32, .36]]))
        self.assertEqual(m.locate_position(arrays, 0, 0, 0, 1), 1)
        with self.assertRaises(KeyError):
            m.locate_position(arrays, 0, 0, 0, 2)
        with self.assertRaises(KeyError):
            m.locate_position(arrays, 1, 0, 0, 2)
        with self.assertRaises(IndexError):
            m.locate_position(arrays, 1, 0, 0, 4)
        value = m.point_at(arrays, 0, 2)
        self.assertEqual((value['t_open'], value['t_closed'], value['simple_t']), ('-inf', -.5, -1.))
        self.assertEqual((value['cp_open'], value['cp_closed']), ('-inf', .02))
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            m.point_at(arrays, 0, 3)
        row['counts'][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'recount'):
            m.recount(row, 4, 2, 2)
        row['counts'][0, 0, 0] -= 1
        row['drop_both'][0] = True
        with self.assertRaisesRegex(ValueError, 'omission'):
            m.locate(row, 4, 0, 2, 2)

    def test_simple_closed_right_endpoints(self):
        cases = [(-np.inf, -.5, -1.), (1., np.inf, 2.), (-.1, 0., 0.),
                 (.35, .4, .4), (-.4, -.35, -.35), (.42, .43, .43),
                 (.42, np.nextafter(.42, np.inf), np.nextafter(.42, np.inf))]
        for lo, hi, expected in cases:
            value = m.simple_threshold(lo, hi)
            self.assertTrue(lo < value <= hi)
            self.assertEqual(value, expected)

    def test_slot_owner_validation(self):
        n = 5
        arrays = dict(offsets=np.array([0, 3, 3, n]), owners=np.array([0, 1, 4]),
                      slots=np.array([0, 1, 1, 0, 2], np.uint32))
        m.verify_slots(arrays, arrays['offsets'], 3)
        arrays['owners'][1] = 2
        with self.assertRaisesRegex(ValueError, 'first native'):
            m.verify_slots(arrays, arrays['offsets'], 3)
        arrays['owners'][1] = 1
        arrays['slots'][3] = 3
        with self.assertRaisesRegex(ValueError, 'first native'):
            m.verify_slots(arrays, arrays['offsets'], 3)

    def test_readonly_bundle_exact_join_histogram_and_segments(self):
        row = toy_rows()
        loc = m.locate(row, 4, 0, 2, 2)
        triples = np.array([[2, 0, 0], [1, 1, 0], [2, 0, 0], [0, 2, 1], [0, 2, 1]], np.uint32)
        raw = ((1200, 1010, 1000), (1150, 1030, 1100), (1050, 1000))
        counts = [np.repeat(np.array(v, np.int16)[:, None], len(m.pp.FIELDS), 1) for v in raw]
        against = [np.repeat(np.array(v, np.int16)[:, None], len(m.t.REF), 1) for v in raw]
        for out in counts[:2]:
            out[:, 3:6] = 2000
            out[:, 6] = 0
        counts[2][:, 3:7] = -1
        with TemporaryDirectory(prefix='tm-summary-unit-', dir=m.t.R / 'tmp') as d:
            root = Path(d)
            bundle = m.Bundle(root)
            bundle.store('slots', triples)
            for dataset, c, a in zip(m.t.DS, counts, against, strict=True):
                bundle.store('counts_' + dataset, c)
                bundle.store('against_' + dataset, a)
            # Force multiple blocks, including exact-score groups that cross a boundary.
            with patch.object(m, 'blocks', lambda n, width=2: ((a, min(a + width, n))
                                                                for a in range(0, n, width))):
                score, owner = m.score_groups(triples, bundle)
                minimum, hist = m.replay_summary(bundle, triples, score, owner, counts, against)
            np.testing.assert_array_equal(owner, [3, 1, 0])
            np.testing.assert_array_equal(score, [2, 1, 2, 0, 0])
            np.testing.assert_array_equal(minimum, [1000, 1010, 1000, 1000, 1000])
            self.assertEqual(hist[0, 3, 0, 1000], 4)
            self.assertEqual(hist[1, 3, 0, 1000], 2)
            self.assertEqual(hist[0, 3, 0, 1010], 1)
            offsets, segments = m.segment_index(bundle, np.array([0, 5, 5]), loc, minimum)
            np.testing.assert_array_equal(offsets[1], offsets[2])
            np.testing.assert_array_equal(segments['full'], [[0, 2], [2, 3], [3, 5]])
            np.testing.assert_array_equal(segments['drop_both'], [[2, 3], [3, 4]])
            np.testing.assert_array_equal(segments['majority'], [[1, 2]])
            np.testing.assert_array_equal(segments['majority_drop_both'], np.empty((0, 2), np.uint32))
            m.pp.verify_counts(counts[0], against[0], self.mask(raw[0]), m.t.REF.index('AP192'))
            bundle.table('criteria', m.comparison_rows(hist))
            record = bundle.seal(dict(phase='P39', schema=1))
            stored, a = m.read(output=root)
            self.assertEqual(stored, record)
            self.assertFalse(a['slots'].flags.writeable)
            self.assertEqual(m.read_table('criteria', root).name, 'criteria.csv')
            np.testing.assert_array_equal(m.paired_at(a, [0, 3])['KSDD2']['counts'][:, 0], [1050, 1000])
            with self.assertRaises(IndexError):
                m.paired_at(a, [-1])
            with self.assertRaises(KeyError):
                m.read_table('../criteria', root)
            path = root / 'slots.npy'
            path.chmod(0o600)
            with path.open('ab') as f:
                f.write(b'broken digest')
            with self.assertRaisesRegex(ValueError, 'array digest'):
                m.read(('slots',), root)

    @staticmethod
    def mask(values):
        return np.packbits(np.arange(m.DRAW_LIMIT)[None, :] < np.array(values)[:, None], axis=1)


def signed_probe():
    key = 'TM0006'
    base = m.t.run_dir(m.t.TAG)
    folder = base / 'signals' / key
    receipt = m.t.load(folder / 'accepted.json')
    stamp = m.tm_run.check()
    assert receipt['stamp'] == stamp
    before = m.t.prior_scan.open_grid()
    p37 = m.t.VERTICES[key]
    axis = before[2][p37]
    grid = base, dict(stamp=stamp, receipts={key: m.t.hashfile(folder / 'accepted.json')}), {key: axis}
    job = key, 0, m.t.WIDTH
    row = m.tm_run.read(grid, job)
    m.recount(row, len(axis), m.t.WIDTH, len(m.t.LINES))
    overlap = m.Overlap(before)
    overlap.add(key, row, axis, 0)
    for dataset in m.t.DS:
        index, arrays = m.sr_index.read_index(dataset, ('offsets', 'slots'))
        n = m.sr_index.total(before)
        a, b = overlap.mapping(arrays['offsets'], n)
        assert len(a) > 0
        old = m.Joint(m.sr_replay.joint, dataset, index, m.sr_replay, index['distinct'])
        picked = arrays['slots'][b[np.linspace(0, len(b) - 1, min(13, len(b)), dtype=int)]]
        tile_count = 0
        for k in np.unique(picked // old.width * old.width):
            raw = old.tile(int(k))
            m.pp.verify_counts(raw['counts'], raw['against'], raw['mask'], m.t.REF.index('AP192'),
                               dataset == m.t.K)
            q = picked[(picked >= k) & (picked < k + old.width)]
            old.compare(raw, q - k, q, {})
            tile_count += 1
        print('signed witness', dataset, key, p37, 'CP slices', overlap.witness.matches,
              'mapped positions', len(a), 'P37 joint tiles', tile_count, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--prior', action='store_true')
    args = parser.parse_args()
    if args.prior:
        signed_probe()
    else:
        unittest.main(argv=[__file__])
