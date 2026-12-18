"""Synthetic boundaries and bounded comparisons for the P59 CPU scan."""
import sys
import unittest

import numpy as np

import ck_grid as u
import ck_probe as probe


class ConditionalPrefixTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(u.TOTAL, 207360)
        self.assertEqual(len(set(u.ENDPOINTS)), 78)
        self.assertEqual([row['choose_fo'] for row in u.labels()], ['ge', 'lt'] * 36)
        self.assertEqual([row['low_id'] for row in u.labels()[::6]],
                         [119] * 4 + [28] * 3 + [88] * 3 + [119] * 2)
        self.assertTrue(np.array_equal(u.ACTIONS[::2, :2], u.ACTIONS[1::2, 1::-1]))
        self.assertEqual(sum(map(probe.prior_count, u.RISK)), 27 * (4 * 192 + 6))
        self.assertEqual(sum(map(probe.cube_count, u.RISK)), 9 * 5)

    def test_low_gate_and_high_gate_are_independent(self):
        for policy_id, (cue, threshold, _, direction) in u.LOW_POLICIES.items():
            near = np.array([np.nextafter(threshold, -np.inf), threshold, np.nextafter(threshold, np.inf)])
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
        self.assertEqual(probe.historical_state('P56', gate, {'Z': np.array([1.29, 1.31, np.inf])}), 1)
        with self.assertRaisesRegex(ValueError, 'exact retained threshold'):
            probe.historical_state('P55', gate, {'Z': np.array([1.29, 1.31, np.inf])})


def example():
    prior = u.histories()
    data = u.prepare(prior)
    keys = ('K041', 'K096', 'K170')
    proofs = probe.cube_proofs(keys=keys)
    for key in keys:
        guard = probe.Witness(prior, proofs)
        row, axis, calls = u.tile(data, u.RISKS_BY_ID[key], guard)
        u.require(len(axis) == 15 and row['counts'].shape == (1, 72, 14)
                  and guard.matches == probe.prior_count(key) and guard.cube_matches == probe.cube_count(key),
                  'P59 historical example coverage')
        print('P59 example', key, 'complete', len(row['u']), 'P56', guard.matches,
              'P55', guard.cube_matches, 'scorer calls', calls, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--example']:
        example()
    else:
        unittest.main()
