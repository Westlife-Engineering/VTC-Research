"""CPU checks for P47's registered masks, routing and archive coordinates."""
import pickle
import unittest

import numpy as np

import du_grid as u
import du_probe as probe
import du_run as scan


class DualScaleTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(u.TOTAL, 191027200)
        self.assertEqual(scan.tasks(), [(risk, 0, 112) for risk in u.RISK])
        self.assertEqual(u.HISTORY_LINES, ((2, 0), (3, 1), (6, 6), (7, 7)))
        self.assertEqual([u.labels()[j]['prior'] for _, j in u.HISTORY_LINES],
                         ['RGD341', 'RGD343', 'RGD093', 'RGD095'])
        self.assertEqual([row['mask'] for row in u.mask_labels()],
                         [f'DUM{i + 1:03}' for i in range(112)])
        self.assertEqual(set(u.ENDPOINTS), {arm for triple in u.TRIPLES for arm in triple})
        self.assertEqual([tuple(u.COLUMNS[col] for col in choice) for choice in u.ACTIONS],
                         list(u.TRIPLES))
        self.assertEqual(sum(probe.prior_count(risk) for risk in u.RISK), 376)
        self.assertEqual(sum(probe.cube_count(risk) for risk in u.RISK), 16)
        self.assertIs(pickle.loads(pickle.dumps(scan.tile_task)), scan.tile_task)
        self.assertIs(u.h.Library.__init__.__globals__['Product'], u.h.Product)

    def test_full_mask_crossing(self):
        cuts31 = np.asarray(sorted(set(u.CP31) | {a for a, _ in u.BANDS} | {b for _, b in u.BANDS}))
        cuts30 = np.asarray(u.CP30)
        nearby31 = np.sort(np.r_[np.nextafter(cuts31, -np.inf), cuts31, np.nextafter(cuts31, np.inf)])
        nearby30 = np.sort(np.r_[np.nextafter(cuts30, -np.inf), cuts30, np.nextafter(cuts30, np.inf)])
        values31, values30 = np.meshgrid(nearby31, nearby30)
        values31, values30 = values31.ravel(), values30.ravel()
        actual = u.masks(values31, values30)
        expected = [values31 >= a for a in u.CP31] + [values30 >= c for c in u.CP30]
        for a, b in u.BANDS:
            for c in u.CP30:
                forward, reverse = [], []
                for cp31, cp30 in zip(values31, values30, strict=True):
                    if cp31 < a:
                        forward.append(False)
                        reverse.append(False)
                    elif cp31 >= b:
                        forward.append(True)
                        reverse.append(True)
                    else:
                        forward.append(cp30 >= c)
                        reverse.append(cp30 < c)
                expected.extend((forward, reverse))
        self.assertEqual(actual.dtype, np.bool_)
        np.testing.assert_array_equal(actual, np.column_stack(expected))

    def test_native_boolean_route_recalibrates_all_directions(self):
        rng = np.random.default_rng(47)
        cal, test = (rng.integers(-24, 24, (size, len(u.ENDPOINTS))) / 8. for size in (43, 30))
        risks = tuple(rng.integers(0, 7, len(score)).astype(np.float64) for score in (cal, test))
        masks = tuple((rng.random(len(score)) > .5).astype(bool) for score in (cal, test))
        y = np.resize(np.asarray([0, 1, 2], np.int8), len(test))
        item = dict(indices=(np.arange(len(cal)), np.arange(len(test))), y=y, scores=(cal, test), c=masks)
        axis = np.r_[np.unique(np.concatenate(risks)), np.inf]
        signals = dict(zip((('cal', u.V), ('test', u.V)), risks, strict=True))
        part_type = u.Library.__init__.__globals__['Product']
        native = part_type(u.V, item, signals, axis)
        dc = np.zeros((len(u.LINES), len(axis), 7), np.int16)
        dr = np.zeros((len(u.LINES), len(axis), 6), np.longdouble)
        self.assertTrue(native.update(1, dc, dr))
        for line, (lo, upper, bg) in enumerate(np.asarray(
                [[u.ENDPOINTS.index(arm) for arm in triple] for triple in u.TRIPLES])):
            for j, cut in enumerate(axis):
                a, b = (scores[np.arange(len(z)), np.where(z < cut, lo, np.where(mask, upper, bg))]
                        for scores, z, mask in zip((cal, test), risks, masks, strict=True))
                boundary = np.sort(a)[(95 * len(a) + 99) // 100 - 1]
                alarm = b > boundary
                self.assertEqual(native.cnt[line, j, 0], np.count_nonzero(alarm & (y == 1)))
                self.assertEqual(native.cnt[line, j, 1], np.count_nonzero(alarm & (y == 0)))
                self.assertEqual(native.cnt[line, j, 2], np.count_nonzero(alarm & (y > 0)))


if __name__ == '__main__':
    unittest.main()
