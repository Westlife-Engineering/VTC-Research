"""CPU checks for P44 closed windows, native addresses, and exact paired rectangles."""
from argparse import ArgumentParser
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

import ms_intersection as m


def bitmap(start, stop, *, reverse=False):
    bits = np.zeros(m.DRAWS, bool)
    bits[start:stop] = True
    return np.packbits(bits[::-1] if reverse else bits)


def synthetic(u, t, rows, slots, bits):
    loc = np.asarray(rows, dtype=np.uint32)
    wins = [m.POP[v].sum(axis=1, dtype=np.int16) for v in bits]
    slots = np.asarray(slots, dtype=np.uint32)
    weak = np.minimum.reduce([v[slots[:, j]] for j, v in enumerate(wins)])
    axes = {m.h.CP: np.asarray(u), **{z: np.asarray(t) for z in m.h.RISK}}
    arrays = dict(loc=loc, slots=slots, weak=weak, route=np.arange(len(loc), dtype=np.int32),
                  score=np.arange(len(loc), dtype=np.int32))
    return m.Surface((None, None, axes), arrays, bits, wins)


def install_fake_native(r):
    def original(z, line, u, states):
        full = r.positions(z, line, u, states) >= 0
        return (np.where(full, m.ALL24, m.ALL24 - 1).astype(np.uint64),
                np.where(full, 129, 0).astype(np.uint16), full, full)
    r.native = original


class IntersectionTest(unittest.TestCase):
    def test_closed_endpoints_and_point_axis_width(self):
        u = np.linspace(0, 1, 16398)
        r = synthetic(u, [1., 2., np.inf], [[4 * len(u) + 1000, 2, 1, 1, 1]], [[0, 0, 0]],
                      [np.stack([bitmap(0, 1300)])] * 3)
        self.assertEqual(r.loc.dtype, np.uint32)
        self.assertGreater(r.axis[0], 65535)
        self.assertEqual(m.closed_cells(r.t_axis(4), 1., 2.), (0, 1))
        self.assertEqual(m.closed_cells(r.t_axis(4), np.nextafter(1., np.inf), 2.), (1, 1))
        self.assertEqual(m.cell(r.t_axis(4), 3.), 2)
        np.testing.assert_array_equal(r.panel(4, 2), [0])
        np.testing.assert_array_equal(r.ids(m.Band(4, 2, (1000,), 0, 2)), [0])
        np.testing.assert_array_equal(r.positions(4, 2, 1000, [0, 1, 2]), [-1, 0, -1])
        self.assertEqual(m.at_position(r, 0)['risk'], 'TM0448')

    def test_point_majority_does_not_imply_joint_and_libraries_stay_separate(self):
        bits = [np.stack([bitmap(0, 1100), bitmap(900, 2000)]),
                np.stack([bitmap(0, 1180, reverse=True), bitmap(0, 1180, reverse=True)]),
                np.stack([bitmap(0, 1230), bitmap(0, 1230)])]
        r = synthetic([.435, .44, np.inf], [1., 2., np.inf],
                      [[0, 2, 0, 1, 1], [0, 2, 1, 1, 1], [0, 2, 2, 1, 0]],
                      [[0, 0, 0], [1, 1, 1], [1, 1, 1]], bits)
        install_fake_native(r)
        out, ids = m.window_summary(r, {}, [m.Band(0, 2, (0,), 0, 2)])
        self.assertEqual((out['expected'], out['full'], out['point_min'], out['same_min'], out['status']),
                         (3, 3, 1100, 200, 'joint_failure'))
        self.assertEqual([out[d + '_same'] for d in m.DS], [200, 1180, 1230])
        self.assertEqual(m.first_joint_loss(r, ids, 0), (1, 1100, 200))
        self.assertIsNone(m.first_joint_loss(r, ids, 2))
        nested = m.intersection(r, np.array([1, 2], np.int32))
        self.assertEqual((nested['same_min'], nested['routes'], nested['all_strong']), (1100, 2, 0))

    def test_native_hole_and_strict_equality(self):
        bits = [np.stack([bitmap(0, 1000)])] * 3
        r = synthetic([.435, .44, np.inf], [1., 2., np.inf], [[0, 2, 0, 1, 0]], [[0, 0, 0]], bits)
        install_fake_native(r)
        band = m.Band(0, 2, (0,), 0, 1)
        out, _ = m.window_summary(r, {}, [band])
        self.assertEqual((out['expected'], out['full'], out['strict'], out['status']),
                         (2, 1, 0, 'incomplete_original'))
        expected = [('example', 'continuous', '')]
        with patch.object(m, 'fixed_windows', return_value=[(expected[0], {}, [band])]):
            row = list(m.window_failures(r))
        self.assertEqual([(x['failure'], x['position'], x['t_state']) for x in row],
                         [('paired', 0, 0), ('original', -1, 1)])
        out, _ = m.window_summary(r, {}, [m.Band(0, 2, (0,), 0, 0)])
        self.assertEqual(out['status'], 'point_failure')

    def test_predeclared_windows_include_both_adjacent_risks(self):
        r = synthetic([.43, .435, .435696935861624, .44, .45, np.inf],
                      [1.25, 1.255, 1.265, 1.295, 1.298, 1.301, 1.305, np.inf],
                      [[1, 2, 1, 1, 1]], [[0, 0, 0]], [np.stack([bitmap(0, 1400)])] * 3)
        all_windows = list(m.fixed_windows(r))
        self.assertEqual(len(all_windows), 25)
        names = ('TM0133', 'TM0148', 'TM0133+TM0148', 'TM0177-wide', 'TM0177-narrow')
        self.assertEqual(tuple(dict.fromkeys(key[0] for key, _, _ in all_windows)), names)
        key, info, bands = all_windows[10]
        self.assertEqual(key, ('TM0133+TM0148', 'continuous', ''))
        self.assertEqual((info['t_lo'], info['t_hi'], info['cp_lo'], info['cp_hi']),
                         (1.255, 1.265, .435, .44))
        self.assertEqual([m.h.RISK[v.z] for v in bands], ['TM0133', 'TM0148'])
        self.assertEqual([tuple(v.cp) for v in bands], [(1, 2, 3), (1, 2, 3)])
        self.assertEqual([(x[1]['t_lo'], x[1]['t_hi']) for x in all_windows if x[0][1] == 'continuous'],
                         [(1.255, 1.265)] * 3 + [(1.295, 1.305), (1.298, 1.301)])
        self.assertEqual([x[1]['historical_cp'] for x in all_windows[:5]], [
            '', '0.435', '0.435696935861624', '0.44', '0.435/0.435696935861624/0.44'])

    def test_native_lane_address_and_exact_rectangle_search(self):
        offset = (4 * len(m.h.LINES) + 2) * 4
        native = dict(change=np.array([0, offset, offset + 1], np.uint32),
                      decisions=np.array([0, m.ALL24, m.ALL24 - 1], np.uint64),
                      conditions=np.array([0, 129, 0], np.uint16))
        _, _, raw, full = m.native_values(native, 4, 2, 4, [0, 1, 3])
        np.testing.assert_array_equal(raw, [True, False, False])
        np.testing.assert_array_equal(full, [True, False, False])
        y, x = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
        masks = np.empty((len(y), 3, m.BYTES), np.uint8)
        masks[x < 2] = bitmap(0, 1100)
        masks[x == 2] = bitmap(900, 2000)
        answer = m.boxes([0., 1., 2.], [0., 1., 2.], y, x, masks, 1000)
        self.assertEqual(answer['cells'], (0, 2, 0, 1))
        self.assertEqual(answer['area'], (1, 2, 1, 1))
        self.assertEqual(m.boxes([0., 1., 2.], [0., 1., 2.], y, x, masks, 1100), {})


    def test_publish_and_verify_small_synthetic_surface(self):
        u_axis = [.43, .435, .435696935861624, .44, np.inf]
        t_axis = [1.25, 1.255, 1.265, 1.295, 1.298, 1.301, 1.305, np.inf]
        line, = (i for i, v in enumerate(m.h.labels()) if v['arm'] == m.WINDOW_ARM)
        rows = [[z * len(u_axis) + u, line, t, 1, int(u != 0)]
                for z in range(len(m.h.RISK)) for u in (1, 2, 3) for t in range(1, 7)
                if (z, u, t) != (1, 2, 2)]
        bits = [np.stack([bitmap(0, 1200)])] * 3
        r = synthetic(u_axis, t_axis, rows, [[0, 0, 0]] * len(rows), bits)
        install_fake_native(r)
        books = {}
        current = {}
        record = {}

        def csv(directory, key, rows, verify, registry, part):
            data = list(rows)
            if verify:
                self.assertEqual(data, books[key])
            else:
                books[key] = data
            current[key] = len(data)
            registry[key] = dict(rows=len(data))

        def seal(path, fields, verify):
            if verify:
                self.assertEqual(fields, record)
            else:
                record.update(fields)

        with patch.object(m, 'source', return_value=(r, {})), patch.object(m, 'spec', return_value={'synthetic': True}), \
                patch.object(m.results, 'rectangle_table', return_value=()), patch.object(m, 'FLOORS', (1000,)), \
                patch.object(m.pp, 'public', side_effect=csv), patch.object(m.h.s.rs, 'fixed', side_effect=seal), \
                patch('builtins.print'):
            m.run(False)
            m.run(True)
        self.assertEqual(record['summary']['windows'], 25)
        self.assertEqual(current['same_draw_peaks'], len(rows))
        self.assertGreater(current['same_draw_window_failures'], 0)
        self.assertGreater(current['same_draw_rectangles'], 0)
        self.assertGreater(current['same_draw_rect_neighbors'], 0)
        self.assertGreater(current['same_draw_point_stability'], 0)


def sample():
    """Read only the signed native/P39 lanes at three fixed gates per risk."""
    m.h.install()
    grid = m.scan.open_grid()
    p39 = m.h.history()
    u_axis = grid[2][m.h.CP]
    line, = (i for i, label in enumerate(m.h.labels()) if label['arm'] == m.WINDOW_ARM)
    for risk, _, window, narrow in m.results.WINDOWS:
        axis = grid[2][risk]
        m.require(np.array_equal(axis, p39[2][risk]), 'P44 native sample risk axis')
        first, last = m.closed_cells(axis, *window)
        states = np.arange(first, last + 1)
        old = m.h.mixture.read(p39, (risk, 0, m.h.mixture.WIDTH), m.NATIVE_FIELDS)
        for cp in m.CP_LEVELS:
            u = m.cell(u_axis, cp)
            a = u // m.h.BATCH * m.h.BATCH
            current = m.scan.read(grid, (risk, a, min(a + m.h.BATCH, len(u_axis))), m.NATIVE_FIELDS)
            historic = m.h.mixture.LEVELS.index(cp)
            v = m.native_values(current, u - a, line, len(axis), states)
            w = m.native_values(old, historic, line, len(axis), states)
            m.require(all(np.array_equal(a, b) for a, b in zip(v, w, strict=True)),
                      f'P44 signed sample {risk} {cp}')
            print('P44 native/P39', risk, cp, 'states', len(states),
                  'raw', int(v[2].sum()), 'full', int(v[3].sum()), flush=True)
        u0, u1 = m.closed_cells(u_axis, m.CP_LEVELS[0], m.CP_LEVELS[-1])
        first_batch = u0 // m.h.BATCH * m.h.BATCH
        native = {a: m.scan.read(grid, (risk, a, min(a + m.h.BATCH, len(u_axis))), m.NATIVE_FIELDS)
                  for a in range(first_batch, u1 + 1, m.h.BATCH)}
        for label, (t0, t1) in [('wide', window), *((('narrow', narrow),) if narrow else ())]:
            lo, hi = m.closed_cells(axis, t0, t1)
            test = np.arange(lo, hi + 1)
            total = raw = full = 0
            witness = None
            for u in range(u0, u1 + 1):
                a = u // m.h.BATCH * m.h.BATCH
                _, _, ok, complete = m.native_values(native[a], u - a, line, len(axis), test)
                total += len(test)
                raw += int(ok.sum())
                full += int(complete.sum())
                missing = np.flatnonzero(~complete)
                if witness is None and len(missing):
                    witness = u, int(test[missing[0]])
            print('P44 native continuous', risk, label, 'u bins', u1 - u0 + 1, 'states', total,
                  'raw', raw, 'full', full, 'first omitted', witness, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sample', action='store_true')
    opts, remaining = parser.parse_known_args()
    if opts.sample:
        m.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
        sample()
    else:
        unittest.main(argv=[sys.argv[0], *remaining])
