"""P43 position decoding and closure tests."""
import unittest

import numpy as np

import mp_positions as pos


class Positions(unittest.TestCase):
    def test_decode_and_closed_thresholds(self):
        levels = np.array(pos.LEVELS)
        loc = np.array([[0, 2, 0, 0, 0], [1, 6, 1, 1, 0], [17, 7, 0, 1, 1]], dtype=np.uint16)
        arrays = dict(loc=loc, cp_levels=levels, cp_bounds=np.column_stack((levels - .1, levels)),
                      risk_cuts=np.array([.4, .5, np.inf, -.2, .9, np.inf]),
                      risk_cut_offsets=np.array([0, 3, 6]), slots=np.tile(np.arange(3)[:, None], (1, 3)),
                      score=np.arange(3))
        for j, d in enumerate(pos.DS):
            arrays['counts_' + d] = np.array([[1001 + j], [1005 + j], [2000 - j]])
        out = pos.decode(np.array([0, 1, 2]), arrays)
        np.testing.assert_array_equal(out['loc'][:, 2:5], [[0, 0, 2], [0, 1, 6], [1, 2, 7]])
        np.testing.assert_array_equal(out['t_bounds'], [[-np.inf, .4], [.4, .5], [-np.inf, -.2]])
        np.testing.assert_array_equal(out['cuts'][:, 1], levels[:3])
        np.testing.assert_array_equal(out['rates'][:, 0], [1001, 1005, 2000])
        cp = np.array([0., levels[1], levels[2], .7])
        risk = {0: np.array([.3, .4, .5, .9]), 1: np.array([-.2, -.1, -.9, 0.])}
        slot, owner, line, masks = pos.encode_routes(out['loc'], out['cuts'], risk, cp)
        np.testing.assert_array_equal(owner[slot], np.arange(3))
        np.testing.assert_array_equal(line[slot], loc[:, 1])
        masks = np.unpackbits(masks[slot], axis=2)[:, :, :len(cp)]
        np.testing.assert_array_equal(masks[:, 0], [[0, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 1]])
        np.testing.assert_array_equal(masks[:, 1], [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]])

    def test_route_identity_uses_action_and_both_masks(self):
        loc = np.zeros((5, 7), np.int32)
        loc[:, 4] = (2, 2, 6, 2, 7)
        loc[1, 3] = 2
        loc[3, 3] = 3
        cuts = np.array([[1., 1.], [1., .9], [1., 1.], [1., 2.], [1., 1.]])
        slot, owner, line, _ = pos.encode_routes(loc, cuts, {0: np.array([0., 1., 2.])},
                                               np.array([0., 1., 2.]))
        np.testing.assert_array_equal(owner[slot], [0, 0, 2, 3, 4])
        np.testing.assert_array_equal(line[slot], loc[:, 4])


if __name__ == '__main__':
    unittest.main()
