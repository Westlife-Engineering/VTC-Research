"""Small CPU regression tests for P49 actions, native routing, and archive counts."""
from itertools import product
import pickle
import unittest
from unittest.mock import patch

import numpy as np

import lc_grid as u
import lc_probe as probe
import lc_run as scan
from ua_probe import POINT


class LowCrossingTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual((u.DEPLOYABLE_TOTAL, u.DIAGNOSTIC_TOTAL, u.TOTAL),
                         (511680000, 51168000, 562848000))
        self.assertEqual(scan.tasks(), [(risk, 0, 15) for risk in u.RISK])
        self.assertEqual(u.HISTORY_LINES, ((104, 64), (105, 65), (102, 66), (103, 67),
                                           (24, 76), (25, 77), (22, 78), (23, 79)))
        self.assertEqual(sum(probe.prior_count(risk) for risk in u.RISK), 960)
        self.assertEqual(tuple(u.TRIPLES[i] for i in u.DEPLOYABLE_LINES),
                         tuple(product(u.upper.UPPER, ('X_OO_8_FR', 'X_OO_8_FO'), u.BACKGROUNDS)))
        rows = u.labels()
        expected = product(('ZO', 'FO', 'FR', 'LO'), ('cal', 'test'), ('X_OO_8_FR', 'X_OO_8_FO'))
        for j, (variant, side, up) in zip(u.DIAGNOSTIC_LINES, expected, strict=True):
            arm = f'X_RO_2_{variant}'
            self.assertEqual(u.TRIPLES[j], (f'{arm}@{side}', up, 'A5_side_3'))
            self.assertEqual((rows[j]['kind'], rows[j]['phase'], rows[j]['replacement']),
                             ('diagnostic', side, arm))
            self.assertEqual((rows[j]['low_cal'], rows[j]['low_test']),
                             (arm, 'X_RO_2_LR') if side == 'cal' else ('X_RO_2_LR', arm))
        self.assertEqual([tuple(u.COLUMNS[col] for col in choice) for choice in u.ACTIONS], list(u.TRIPLES))
        self.assertEqual([row['mask'] for row in u.mask_labels()], [f'LCM{i + 1:03}' for i in range(15)])
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)

    def test_masks_include_equality_at_all_cuts(self):
        cuts = np.asarray(u.LEVELS, dtype=np.float64)
        observations = np.r_[np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf)]
        actual = u.masks(observations)
        expected = np.asarray([[float(cp) >= cut for cut in u.LEVELS] for cp in observations])
        self.assertEqual(actual.dtype, np.bool_)
        np.testing.assert_array_equal(actual, expected)
        self.assertIs(u.read_masks((None, None, {'masks-test-VisA': actual}), 'VisA', 'test'), actual)

    def test_native_phase_routing_and_calibration(self):
        rng = np.random.default_rng(49)
        phases = ('cal', 'test')
        parts = (43, 36)
        risk = tuple(rng.integers(0, 6, size).astype(np.float64) for size in parts)
        concentration = tuple(rng.choice([.42, .435, .44, .45], size) for size in parts)
        originals = {phase: {arm: rng.integers(-16, 17, size).astype(np.float64) / 8
                             for arm in set(u.ENDPOINTS) - u.DIAGNOSTIC.keys()}
                     for phase, size in zip(phases, parts, strict=True)}
        native_scores = tuple(np.column_stack([originals[phase][u.score_arm(arm, phase)]
                                               for arm in u.ENDPOINTS]) for phase in phases)
        y = np.resize(np.asarray([0, 1, 2], np.int8), parts[1])
        item = dict(indices=tuple(np.arange(n) for n in parts), scores=native_scores, y=y, c=concentration)
        axis = np.r_[np.unique(np.concatenate(risk)), np.inf]
        signals = dict(zip(((phase, u.V) for phase in phases), risk, strict=True))
        part_type = u.Library.__init__.__globals__['Product']
        native = part_type(u.V, item, signals, axis)
        dc = np.zeros((len(u.LINES), len(axis), 7), np.int16)
        dr = np.zeros((len(u.LINES), len(axis), 6), np.longdouble)
        for cp in (.435, .44):
            self.assertTrue(native.update(cp, dc, dr))
            for line, (low, upper, background) in enumerate(u.TRIPLES):
                for j, cut in enumerate(axis):
                    selected = []
                    for ph, z, c in zip(phases, risk, concentration, strict=True):
                        actions = originals[ph]
                        if '@' in low:
                            alt, only = low.split('@')
                            arm = alt if only == ph else 'X_RO_2_LR'
                        else:
                            arm = low
                        selected.append(np.where(z < cut, actions[arm],
                                                 np.where(c >= cp, actions[upper], actions[background])))
                    a, b = selected
                    boundary = np.sort(a)[(95 * len(a) + 99) // 100 - 1]
                    alarm = b > boundary
                    counts = (np.count_nonzero(alarm & (y == 1)), np.count_nonzero(alarm & (y == 0)),
                              np.count_nonzero(alarm & (y > 0)))
                    np.testing.assert_array_equal(native.cnt[line, j, :3], counts)
        np.testing.assert_array_equal(np.cumsum(dc, axis=1), native.cnt)

    def test_archive_separates_direction_classes(self):
        states = 3
        change = np.arange(0, u.WIDTH * len(u.LINES) * states, states, dtype=np.uint32)
        counts = np.zeros((u.WIDTH, len(u.LINES), len(u.FIELDS)), dtype=np.uint16)
        counts[0, 0, 0] = 1
        counts[0, u.DIAGNOSTIC_LINES[0], 0] = 2
        row = dict(counts=counts, change=change, decisions=np.zeros(len(change), np.uint64),
                   conditions=np.zeros(len(change), np.uint16), u=np.array([], np.uint16),
                   line=np.array([], np.uint8), state=np.array([], np.uint16),
                   drop_fp=np.array([], bool), drop_both=np.array([], bool))
        stats = scan.inspect(row, states)
        self.assertEqual((stats['deployable_states'], stats['diagnostic_states']), (7200, 720))
        key = u.FIELDS[0]
        self.assertEqual((stats[key], stats['deployable_' + key], stats['diagnostic_' + key]), (3, 1, 2))

    def test_historical_witness_detects_a_state_change(self):
        axis = np.array([0., 1., np.inf])
        risk = u.RISK[0]
        cut = 2

        def empty_lanes(width, height):
            size = width * height
            return dict(counts=np.zeros((width, height, len(u.FIELDS)), np.uint16),
                        change=np.arange(size, dtype=np.uint32) * len(axis),
                        decisions=np.zeros(size, np.uint64), conditions=np.zeros(size, np.uint16),
                        u=np.array([], np.uint16), line=np.array([], np.uint8),
                        **{field: np.array([]) for field in POINT})

        old = empty_lanes(u.WIDTH, len(u.upper.LINES))
        row = empty_lanes(1, len(u.LINES))
        prior = None, None, {risk: axis, u.CP: u.LEVELS}
        with patch.object(u.upper_scan, 'read', return_value=old) as read_prior:
            guard = probe.Witness(prior)
            guard(risk, cut, axis, row)
            self.assertEqual(guard.matches, 8)
            read_prior.assert_called_once_with(prior, (risk, 0, u.WIDTH))
            row['decisions'][u.HISTORY_LINES[-1][1]] = 1
            with self.assertRaisesRegex(ValueError, 'decisions'):
                guard(risk, cut, axis, row)


if __name__ == '__main__':
    unittest.main()
