"""CPU tests for nearest-neighbour censoring, shift direction and matching tiers."""
import unittest
import numpy as np
import torch
from e002.inc_match import average, maps, match, rank, shifted


class MatchTests(unittest.TestCase):
    def test_rank_ties(self):
        np.testing.assert_allclose(rank(np.array([2, 1, 1, 4])), [.625, .25, .25, .875])
        self.assertIsNone(average(np.array([np.nan]), np.array([1.])))
        self.assertEqual(average(np.array([.3, np.nan]), np.array([.5, .5])), .3)

    def test_shift(self):
        np.testing.assert_array_equal(shifted(np.array([0, 49]), [1.05, -2]), [[2, -1], [4, 0]])

    def test_censored(self):
        features = dict(taps=(16,), dev=torch.full((1, 576), .2),
                        match_cell=torch.arange(576)[None],
                        top5_pos=torch.arange(5).repeat(1,576,1),
                        top5_cos=torch.tensor([.9, .8, .7, .6, .5]).repeat(1,576,1))
        a = maps(features, 16, (0, 0))
        self.assertTrue(a["shifted_known"][0])
        self.assertFalse(a["shifted_known"][500])
        self.assertEqual(a["top5_unique"][0], 2)
        self.assertTrue(np.isnan(a["shifted_identified"][500]))
        self.assertEqual(a["shifted_lower_bound"][500], .5)
        features["dev"][0,1]=.01
        with self.assertRaises(ValueError):
            maps(features, 16, (0, 0))

    def test_matching(self):
        base = dict(product="p", bin="tiny", camera="C1", fraction=.001, code="a", offset_V=1.)
        case = dict(base, group="hard", pair_id="h")
        exact = dict(base, group="easy", pair_id="e", fraction=.0003)
        other = dict(exact, camera="C2", pair_id="o", fraction=.001)
        self.assertEqual(next(match([case, other, exact],"hard","easy"))["control"], "e")
        self.assertEqual(next(match([case, other],"hard","easy"))["tier"], "other_camera")
        self.assertEqual(next(match([case],"hard","easy"))["tier"], "unmatched")
