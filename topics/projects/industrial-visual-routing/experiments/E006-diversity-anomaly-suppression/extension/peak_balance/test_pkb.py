"""Synthetic checks for the P57 arithmetic, registry, and native binding."""
import pickle
import unittest

import numpy as np

import pkb_grid as u
import pkb_probe as probe
import pkb_run as scan


class PeakBalanceTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(u.RISK, tuple(f'PKB{i:04}' for i in range(1, 361)) + u.REFERENCES)
        self.assertEqual(u.DESIGN[u.RISK[0]], (-4., -4.))
        self.assertEqual(u.DESIGN[u.RISK[14]], (-4., 1.))
        self.assertEqual(u.DESIGN[u.RISK[15]], (-2., -4.))
        self.assertEqual(u.DESIGN[u.RISK[359]], (4., 1.))
        self.assertEqual(u.TOTAL, 143270400)
        self.assertEqual(len(u.PRIORS), 54)
        self.assertEqual(len(u.P39), 75)
        self.assertEqual(sum(probe.prior_count(key) for key in u.RISK), 2656800)
        self.assertEqual(scan.tasks(), [(key, 0, 3) for key in u.RISK])

    def test_native_binding(self):
        self.assertEqual(u.mask_cells.__defaults__, (range(3),))
        self.assertEqual(u.base.mask_cells.__defaults__, (range(112),))
        self.assertIs(u.tile.__globals__['mask_cells'], u.mask_cells)
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)
        self.assertIs(scan.tile_task.__globals__['u'], u)
        self.assertIs(scan.tile_task.__globals__['witness'], probe)
        self.assertEqual(scan.policy_scan.TAG, 'policy-range')
        self.assertTrue(set(u.base.ENDPOINTS) <= set(u.ENDPOINTS))
        self.assertEqual([tuple(u.COLUMNS[i] for i in row) for row in u.ACTIONS],
                         [u.policy.TRIPLES[i] for i in u.P56_LINES])
        self.assertEqual([row['p56_line'] for row in u.labels()], list(u.P56_LINES))

    def test_gate_equality(self):
        levels = np.asarray(u.CP31)
        values = np.r_[np.nextafter(levels, -np.inf), levels, np.nextafter(levels, np.inf)]
        np.testing.assert_array_equal(u.masks(values, values), values[:, None] >= levels)
        np.testing.assert_array_equal(u.masks(values, values),
                                      u.base.masks(values, values)[:, u.HISTORY_MASKS])

    def test_historical_operation_order(self):
        rng = np.random.default_rng(623)
        x = rng.standard_normal((29, 4, 576))
        normal, query = x[:15], x[15:]
        observed = u.features(query, normal)
        p50 = [(key, old) for key, (stage, old) in u.PRIORS.items() if stage == 'P50']
        idx = [u.RISKS_BY_ID[key] for key, _ in p50]
        expected = u.tails.features(query, normal, [old for _, old in p50])
        np.testing.assert_array_equal(observed[idx].view('u8'), expected.view('u8'))
        p39 = list(u.P39.items()) + [(key, old) for key, (stage, old) in u.PRIORS.items() if stage == 'P47']
        idx = [u.RISKS_BY_ID[key] for key, _ in p39]
        expected = u.mixture.extend(query, normal, [u.mixture.RISK.index(old) for _, old in p39])
        np.testing.assert_array_equal(observed[idx].view('u8'), expected.view('u8'))

    def test_signed_peak_weights(self):
        rng = np.random.default_rng(719)
        x = rng.standard_normal((20, 4, 576))
        field = u.m.risk.normalized(x, 14, (0, 2))[:, u.m.LAYERS['four']].mean(1)
        ordered = np.sort(field, axis=1)
        top, second = ordered[:, -1], ordered[:, -2]
        for a in (-4., -.3125, 4.):
            gain = -4.
            key = u.RISK[u.SETTINGS.index((a, gain))]
            expected = .5 * (1 + a) * top + .5 * (1 - a) * second - gain * field.mean(1)
            np.testing.assert_allclose(u.features(x[14:], x[:14], [key])[0],
                                       u.m.robust(expected, 14)[14:], atol=1e-13, rtol=1e-13)


if __name__ == '__main__':
    unittest.main()
