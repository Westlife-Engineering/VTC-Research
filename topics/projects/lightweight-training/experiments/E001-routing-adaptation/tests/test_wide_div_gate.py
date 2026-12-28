import unittest
import numpy as np

from lt.wide_div_gate import edges, decide, decisions, permutations, contrast


class TestGate(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(edges([15,16,33]), 0)
        self.assertEqual(edges([0,1,16,17]), 4)
        self.assertEqual(edges(range(256)), 480)
        self.assertEqual(decide([0,1],1), "wide")
        self.assertEqual(decide([0,1],1.5), "div")
        for bad in ([0,0], [256], [-1]):
            with self.assertRaises(ValueError):
                edges(bad)

    def test_layout_only(self):
        row = dict(view_id="q", visibility="visible")
        query = {(k,"wide","q"):dict(idx=list(range(k))) for k in (16,64)}
        cut = {16:15.5, 64:16}
        expected = decisions([row],query,cut)
        self.assertEqual([r["route"] for r in expected], ["div","wide"])
        row.update(visibility="normal", questions=dict(vis="changed"))
        self.assertEqual(expected, decisions([row],query,cut))

    def test_permutation_and_controls(self):
        flag = np.array([1,0,0,1,1,0],bool)
        null = permutations(flag,3)
        self.assertTrue(np.all(null[:,:3].sum(axis=1) == 1))
        self.assertTrue(np.all(null[:,3:].sum(axis=1) == 2))
        out = contrast(np.array([1,1,0,0,1,0]), np.array([0,0,1,0,1,0]),
                       flag, null, np.repeat([0,1,2],2))
        self.assertEqual((out["actual"],out["reverse"],out["union"]), (3,2,4))
        self.assertEqual((out["wide_up"],out["wide_down"]), (1,1))
        self.assertEqual((out["div_up"],out["div_down"]), (1,0))
