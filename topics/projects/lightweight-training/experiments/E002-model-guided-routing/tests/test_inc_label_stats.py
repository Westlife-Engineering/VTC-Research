"""J8 controls for common-mode competition, reuse and factorial averaging."""
import unittest
import numpy as np

from e002.inc_label_stats import CODES, TESTS, factors, get_weights, signed_pair


class LabelGridStatsTest(unittest.TestCase):
    def test_both_directions(self):
        rows = np.zeros((4,8))
        rows[0,:2] = [3,1]
        a,b = CODES[:2]
        one = signed_pair(rows,a,b)
        self.assertEqual((one["sum_win"],one["both"]),(1,0))
        rows[1,1]=2
        two = signed_pair(rows,a,b)
        self.assertEqual((two["both"],two["specific_lift"],two["normal_both"]),(1,1,0))
        rows[2:] = rows[:2]
        self.assertEqual(signed_pair(rows,a,b)["corrected_both"],0)
        self.assertEqual(signed_pair(rows+np.arange(4)[:,None],a,b),signed_pair(rows,a,b))
        self.assertEqual(signed_pair(np.zeros((4,8)),a,b)["sum_tie"],1)

    def test_image_counts_once(self):
        def edge(c,l,r):
            return dict(product="A",camera=c,left=l,right=r)
        prod,g,w = get_weights([edge(1,"a","b"),edge(1,"a","c"),edge(2,"d","e")])
        self.assertEqual(prod,["A"])
        np.testing.assert_allclose(w,[.25,.25,.5])
        edges = [edge(1,"a","b"),edge(1,"b","c"),edge(1,"c","d")]
        _,_,w = get_weights(edges)
        np.testing.assert_allclose(w,[.375,.25,.375])

    def test_support_sign(self):
        ad = np.ones((4,3,len(TESTS)))
        ad[[1,3]] = 0
        z = {"ad":ad,"qwen":ad*.5}
        y = list(factors(z,np.ones((3,3))))
        x = {a["contrast"]:a["value"] for a in y if a["model"]=="ad-qwen"}
        self.assertEqual(x["support"],.5)
        self.assertEqual(x["query"],0)
        self.assertEqual(x["support_x_query"],0)
