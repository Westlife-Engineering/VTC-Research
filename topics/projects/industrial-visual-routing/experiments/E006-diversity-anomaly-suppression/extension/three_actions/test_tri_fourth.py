import unittest

import numpy as np

import tri_fourth as fourth


class FourthComparatorTests(unittest.TestCase):
    def test_roles_and_reverse_at_a_tie(self):
        select = fourth.select
        trial = 5967
        row = dict(cell='H04-CP48', side='diffuse',
                   **dict(zip(('low', 'upper', 'other'), select.TRIPLES[trial], strict=True)))
        h = np.zeros((len(select.NAMES), 4), bool)
        h[select.NAMES.index('H04')] = [True, True, True, False]
        cp = np.zeros((4, len(fourth.cm.NAMES)))
        cp[:, fourth.cm.NAMES.index('CP48')] = [.4, .5, .6, .4]
        table = np.tile(np.arange(len(select.IDS))[:, None], (1, 4))
        lib = dict(scores={ph: table for ph in select.PHASES})
        indicator = {ph: (h, cp) for ph in select.PHASES}
        scores, routes, branches = fourth.make_scores(row, np.array([.5]), lib, indicator)
        l, u, b = map(select.IDS.get, select.TRIPLES[trial])
        np.testing.assert_array_equal(branches['cal'], [[1, 2, 2, 0]])
        np.testing.assert_array_equal(scores['cal'], routes['test'])
        np.testing.assert_array_equal(scores['cal'][0], [
            [u, b, b, l], [u, u, u, l], [b, b, b, l],
            [u, l, l, l], [l, b, b, l], [b, u, u, l]])

    def test_four_operating_points_preserve_alarm_movements(self):
        labels = np.array([0, 1, 2, 0, 1, 2])
        products = np.array([0, 0, 0, 1, 1, 1])
        positions = [np.flatnonzero(products == j) for j in range(2)]
        g = np.array([[.5, .4, .6, .2, .3, .4]])
        w = np.array([[.4, .7, .6, .3, .1, .5]])
        lines = np.array([[[.5, .3], [.4, .4]]])
        alarms, moves = fourth.alarm_factor(g, w, lines, products, positions, labels)
        np.testing.assert_array_equal(alarms[0], [
            [0, 0, 1, 0, 0, 1], [1, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 1], [0, 1, 1, 0, 0, 1]])
        np.testing.assert_array_equal(moves[..., 2] - moves[..., 3],
                                      (alarms[0].astype(int) - alarms[0, :1]).reshape(1, 4, 2, 3))

    def test_single_images_match_brute_force_with_ties(self):
        c_product = np.repeat([0, 1], 20)
        t_product = np.repeat([0, 1], 3)
        labels = np.tile([0, 1, 2], 2)
        g_cal = np.tile(np.r_[np.zeros(18), 2, 3], 2)[None, :]
        w_cal = g_cal.copy()
        w_cal[0, [18, 19, 35, 37]] = [1, 1, 4, 4]
        g_test = np.array([[1, 1, 3, 3, 3, 4]], float)
        w_test = np.array([[2, 2, 3, 2, 5, 4]], float)
        for rule in fourth.RULES:
            gc, wc, gt, wt = map(lambda v: fourth.strict_units(v, rule), (g_cal, w_cal, g_test, w_test))
            cuts = np.array([[list(fourth.interval.cutpoints(x[:, c_product == j])[0][0]
                                    for j in range(2)) for x in (gc, wc)]])
            cal, test = fourth.single_effects(gc, wc, gt, wt, cuts, c_product, t_product, labels)
            self.assertGreater(np.count_nonzero(cal), 0)
            self.assertGreater(np.count_nonzero(test), 0)
            for i, cat in enumerate(c_product):
                after = wc.copy()
                after[0, i] = gc[0, i]
                cutoff = fourth.interval.cutpoints(after[:, c_product == cat])[0][0]
                for j, part in enumerate((gt, wt)):
                    for label in range(3):
                        take = (t_product == cat) & (labels == label)
                        expected = ((part[0, take] > cutoff).sum()
                                    - (part[0, take] > cuts[0, 1, cat]).sum())
                        self.assertEqual(cal[0, j, label, i], expected)
            take = np.flatnonzero(labels == 1)
            for line in range(2):
                cutoff = cuts[0, line, t_product[take]]
                expected = (gt[0, take] > cutoff).astype(int) - (wt[0, take] > cutoff).astype(int)
                np.testing.assert_array_equal(test[0, line], expected)

    def test_deletion_uses_one_shared_product_and_opposite_fp_direction(self):
        products = np.zeros((1, len(fourth.ARMS), 3, len(fourth.READINGS)))
        gb, w2b = [fourth.ARMS.index(a) for a in fourth.ATTRIBUTION]
        products[0, 0, :, 0] = [3, 4, 5]
        products[0, gb, :, 0] = [4, 3, 1]
        products[0, w2b, :, 0] = [2, 1, 3]
        products[0, 0, :, 1] = [1, 2, 3]
        products[0, gb, :, 1] = [2, 3, 1]
        products[0, w2b, :, 1] = [3, 2, 5]
        products[0, 0, :, 7] = [.1, .5, .9]
        products[0, w2b, :, 7] = [.3, .2, .7]
        margins = fourth.deletion_margins(products)[0]
        np.testing.assert_array_equal(margins[:, :, 0], [[5, 3, 0], [5, 3, 4]])
        np.testing.assert_array_equal(margins[:, :, 1], [[-1, -1, 2], [2, 4, 2]])
        np.testing.assert_allclose(margins[1, :, 2], [.25, 0., .05], atol=1e-14)
        self.assertEqual(fourth.deletion_margins(products[:, :, :1]).shape, (1, 2, 0, 4))


if __name__ == '__main__':
    unittest.main()
