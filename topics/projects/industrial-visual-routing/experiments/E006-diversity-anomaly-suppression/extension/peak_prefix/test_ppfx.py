"""Synthetic boundaries and bounded comparisons for the P61 CPU scan."""
import sys
import unittest

import numpy as np

import ppfx_grid as u
import ppfx_probe as probe


class PeakPrefixTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(u.TOTAL, 207360)
        self.assertEqual(len(set(u.ENDPOINTS)), 78)
        self.assertEqual([row['choose_fo'] for row in u.labels()], ['ge', 'lt'] * 36)
        self.assertEqual([row['low_id'] for row in u.labels()[::6]], [0, 119] * 4 + [16, 28] * 2)
        self.assertEqual({row['signal'] for row in u.labels()}, {'PKB0131'})
        self.assertTrue(np.array_equal(u.ACTIONS[::2, :2], u.ACTIONS[1::2, 1::-1]))
        self.assertEqual(sum(map(probe.prior_count, u.RISK)), 36 * 2 * 192 + 24 * 2)
        self.assertEqual(probe.prior_count('K096'), 72 + 24)
        self.assertEqual(probe.prior_count('K180'), 72 + 24)
        self.assertEqual({gate.old_line for gate in probe.overlaps('K096')['P57']}, {0, 1, 3, 4, 6, 7})

    def test_low_gate_and_high_gate_are_independent(self):
        for policy_id, (cue, threshold, _, direction) in u.LOW_POLICIES.items():
            near = (np.array([np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)])
                    if policy_id else np.zeros(3))
            z = np.array([1.29, 1.30, 1.31])
            cp = near if cue == 'CP31' else np.array([0.43, 0.435, 0.45])
            axes = {'Z-test': z, cue + '-test': near}
            low, high, replace = u.branches(('Z', 1.30, 0.44, policy_id), axes, '-test', cp)
            np.testing.assert_array_equal(low, [True, False, False])
            np.testing.assert_array_equal(high, [False, False, False] if cue == 'CP31' else [False, False, True])
            np.testing.assert_array_equal(replace, [direction == 'lt', direction == 'ge', direction == 'ge'])

    def test_native_risk_and_integer_prefix_gaps(self):
        blocks = {key: np.array([[0., 1., 4.]]) for key in u.SPLITS}
        axis, native, offsets = u.grid(blocks, 0)
        self.assertEqual(len(axis), 15)
        for key, values in blocks.items():
            np.testing.assert_array_equal(values.T < axis, values.T < native[key[1]][offsets[key[1]]])
        gate = probe.Gate(0, 0, 'Z', 0, 0, 1.30)
        self.assertEqual(probe.historical_state('P57', gate, {'Z': np.array([1.29, 1.31, np.inf])}), 1)
        with self.assertRaisesRegex(ValueError, 'threshold domain'):
            probe.historical_state('P57', gate, {'Z': np.array([1.27, 1.29])})


def example():
    prior = u.histories()
    data = u.prepare(prior)
    keys = ('K001', 'K096', 'K180')
    proofs = probe.cube_proofs(keys=keys)
    for key in keys:
        guard = probe.Witness(prior, proofs)
        row, axis, calls = u.tile(data, u.RISKS_BY_ID[key], guard)
        u.require(len(axis) == 15 and row['counts'].shape == (1, 72, 14)
                  and guard.matches == probe.prior_count(key) and guard.cube_matches == probe.cube_count(key),
                  'P61 historical example coverage')
        print('P61 example', key, 'complete', len(row['u']), 'P57', guard.matches,
              'scorer calls', calls, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--example']:
        example()
    else:
        unittest.main()
