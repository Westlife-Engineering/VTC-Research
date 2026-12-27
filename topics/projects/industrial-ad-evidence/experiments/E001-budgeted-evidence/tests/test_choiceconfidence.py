import unittest

import numpy as np

from choiceconfidence.score import choice, prediction, risks


class TestConfidence(unittest.TestCase):
    def test_tie_and_cost(self):
        w = choice(np.array([[[3, 3], [0, 1]]]))
        np.testing.assert_array_equal(w, [[[.5, .5], [0, 1]]])
        np.testing.assert_array_equal(w.sum(-1), [[1, 1]])

    def test_legal_mass(self):
        arm = dict(scores=[[0]*5]*2, top=[1, 1], mass=[.8, .4])
        _, _, conf = prediction(arm, [1, 2, 3, 4, 5])
        np.testing.assert_allclose(conf, [.2, .1])

    def test_semantic_order(self):
        arm = dict(scores=[[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], top=[1, 2], mass=[1, 1])
        for order, moved in (("BACD", 0), ("ABDC", 1)):
            values = risks(arm, arm, ["ABCD", order], [1, 2, 3, 4, 5])
            self.assertEqual(values["unstable"], [moved]*2)
            np.testing.assert_array_equal(values["blind_close"], [0, 0])
