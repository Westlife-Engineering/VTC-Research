"""Check P62's coordinates, arithmetic, and inherited native lane binding."""
import pickle
import unittest

import numpy as np

import tp_grid as u
import tp_probe as probe
import tp_run as scan


class ThirdPeakTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(u.RISK, tuple(f'TP{i:04}' for i in range(1, 226)))
        self.assertEqual(u.DESIGN[u.RISK[0]], (-.625, -6., -.1875))
        self.assertEqual(u.DESIGN[u.RISK[-1]], (0., 6., 0.))
        self.assertEqual(u.TOTAL, 33_210_000)
        self.assertEqual(len(u.PRIORS), 15)
        self.assertEqual(sum(map(probe.prior_count, u.RISK)), 2_214_000)
        self.assertEqual(scan.tasks(), [(key, 0, 3) for key in u.RISK])

    def test_native_binding(self):
        self.assertEqual(u.mask_cells.__defaults__, (range(3),))
        self.assertIs(u.tile.__globals__['mask_cells'], u.mask_cells)
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)
        self.assertIs(scan.tile_task.__globals__['u'], u)
        self.assertIs(scan.tile_task.__globals__['witness'], probe)
        self.assertEqual(u.COLUMNS, u.p57.COLUMNS)
        self.assertEqual(u.TRIPLES, u.p57.TRIPLES[:3])
        self.assertEqual([tuple(u.COLUMNS[i] for i in row) for row in u.ACTIONS], list(u.TRIPLES))
        self.assertEqual([row['p56_line'] for row in u.labels()], [0, 2, 3])

    def test_zero_beta_historical_fp64(self):
        x = np.random.default_rng(623).standard_normal((29, 4, 576))
        normal, query = x[:15], x[15:]
        risks, old = zip(*[(key, before) for key, (_, before) in u.PRIORS.items()], strict=True)
        np.testing.assert_array_equal(u.features(query, normal, risks).view('u8'),
                                      u.p57.features(query, normal, old).view('u8'))

    def test_signed_beta_fp64(self):
        n = 15
        x = np.random.default_rng(719).standard_normal((29, 4, 576))
        values = u.m.risk.normalized(x, n, (0, 2))[:, u.m.LAYERS['four']].mean(1)
        ordered = np.sort(values, axis=1)
        top, two, three = (ordered[:, -width:].mean(1) for width in (1, 2, 3))
        keys = [key for key in u.RISK if key not in u.PRIORS]
        expected = []
        for key in keys:
            a, b, gain = u.DESIGN[key]
            expected.append(u.m.robust((1. - a) * two + a * top + b * (three - two)
                                       - gain * values.mean(1), n)[n:])
        np.testing.assert_array_equal(u.features(x[n:], x[:n], keys).view('u8'), np.asarray(expected).view('u8'))


if __name__ == '__main__':
    unittest.main()
