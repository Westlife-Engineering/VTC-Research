"""Synthetic CPU checks for N7. No models, pixels or run directory."""
import unittest
from itertools import product

import numpy as np

from e002 import inc_gain_stats as n7


def sample():
    p = dict(product="toy", camera="C1", batch="expand_1", support={"R1":"a", "R2":"b"},
             normal={"view_id":"n"}, visible={"view_id":"v"})
    rows = []
    for s, a, role, c in product(n7.SUPPORTS, n7.ROUTES, n7.ROLES, n7.CELLS):
        view = p[role]["view_id"]
        q, r = n7.SIZES[a]
        rows.append(dict(pair_id="pair", support=s, support_view_id=p["support"][s],
                         role=role, view_id=view, question_id=view+"::binary",
                         product=p["product"], batch=p["batch"], camera=p["camera"],
                         route=a, cell=c, rows_query=q, rows_ref=r, overlap=q,
                         first_token=n7.NO, library_token=n7.NO, pred="No", library="No",
                         yes=0, invalid=0, tie=0, changed_tie=0, strict="", period="No",
                         m=1 if role == "visible" else 0, g16=1))
    return rows, {"pair":p}


class GainStatsTests(unittest.TestCase):
    def test_four_cells_and_binary_transitions(self):
        x = np.array([[0,1,1,0], [1,0,0,1], [0,0,1,1], [1,1,0,0], [0,1,0,0]])
        np.testing.assert_array_equal(n7.interaction(x), [1,-1,0,0,.5])
        summary = n7.summary(x)
        self.assertAlmostEqual(summary["I"], .1)
        self.assertAlmostEqual(summary["d10_00"], .2)
        self.assertAlmostEqual(summary["d01_11"], 0)
        flips = {(z["reference"], z["cell"]):z for z in n7.transitions(x)}
        self.assertEqual(len(flips), 5)
        self.assertEqual(flips["00", "10"]["zero_to_one"], 2)
        self.assertEqual(flips["00", "10"]["one_to_zero"], 1)
        self.assertEqual(flips["11", "10"]["one_to_zero"], 2)

    def test_cluster_draws_preserve_all_items_and_cells(self):
        # Two items per product. Compare to literal duplication of full products.
        x = np.array([[[0,1,1,0], [1,0,0,1]], [[1,0,0,1], [1,0,0,1]], [[0,1,0,0], [0,0,0,0]]])
        w = n7.bootstrap(3, 50, 42)[1:]
        summary = n7.summary(x.sum(1), w, scale=2)
        draws = [n7.interaction(np.repeat(x, row, axis=0)).mean() for row in w]
        self.assertEqual(summary["I"], n7.interaction(x).mean())
        np.testing.assert_allclose([summary["I_lo"], summary["I_hi"]], np.quantile(draws, [.025,.975]))
        self.assertEqual((summary["products_up"], summary["products_down"]), (1,1))

    def test_fold_specific_frozen_gates_and_strict_ties(self):
        m = np.zeros((2,2,4))
        m[:,1] = [1,2,3,4]
        g = np.full_like(m, 9)
        params = [dict(cuts=dict(f28=1,m28=1,g16=9),
                       stats={"f28":dict(mean=[v, 7], sd=[2,2])}) for v in (1,3)]
        scores, gates = n7.signals(m,g,"all28",params)
        np.testing.assert_array_equal(scores["f"][:,1], [[1,1.5,2,2.5],[0,.5,1,1.5]])
        np.testing.assert_array_equal(gates["gate_f"][:,1], [[0,1,1,1],[0,0,0,1]])
        self.assertFalse(gates["gate_g16"].any())
        self.assertFalse(gates["gate_m"][:,:,0].any())
        self.assertEqual(n7.signals(m,None,"ad",[])[1], {})

    def test_baseline_and_role_identity(self):
        rows, pairs = sample()
        data = n7.index(reversed(rows), pairs)
        old = {("R1","pair"):dict(product="toy", scores={"ad":(1,0)})}
        def read():
            return n7.metrics(data, ["pair"], "R1", "ad", old, {("R1","pair"):("No","No")},
                              {("R1","toy"): {}})
        values, binary, scores = read()
        self.assertEqual(set(scores), {"m"})
        self.assertIn("V_strict_invalid", binary)
        self.assertNotIn("N_gate_f", values)
        np.testing.assert_array_equal(values["V_strict_invalid"], [[1,1,1,1]])
        np.testing.assert_array_equal(values["V_period_invalid"], [[0,0,0,0]])
        np.testing.assert_array_equal(values["m_D"], [[1,1,1,1]])
        np.testing.assert_array_equal(values["m_C"], [[.5,.5,.5,.5]])
        data["R1","ad","pair","visible","00"]["m"] = 0
        with self.assertRaisesRegex(ValueError, "00 drift"):
            read()

    def test_bad_keys_and_cross_route_geometry(self):
        rows, pairs = sample()
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], support_view_id="b")]+rows[1:],
                    [dict(rows[0], view_id="n")]+rows[1:], [dict(rows[0], g16=.5)]+rows[1:]):
            with self.assertRaises(ValueError):
                n7.index(bad, pairs)

    def test_auc_half_ties_all_crosses(self):
        # Pair wins 1/2, but 1,1,0,half among the four crosses.
        x = np.repeat(np.array([[[2],[1]], [[0],[0]]]), 4, axis=2)
        np.testing.assert_array_equal(n7.auc(x), [.625]*4)

    def test_primary_requires_both_supports(self):
        def decision(a,b):
            rows = [dict(route="all28", metric="N_gate_f", support=s, I=i, I_lo=l, I_hi=h)
                    for s,(i,l,h) in zip(n7.SUPPORTS, (a,b))]
            return n7.primary(rows)["decision"]
        strong, weak = (.02,.001,.03), (.01,-.01,.019)
        self.assertEqual(decision(strong,strong), "prioritize")
        self.assertEqual(decision(strong,weak), "unresolved")
        self.assertEqual(decision(strong,(.04,0,.08)), "unresolved")
        self.assertEqual(decision(weak,weak), "lower_priority_at_this_dose")
        self.assertEqual(decision(weak,(.01,0,.02)), "unresolved")


if __name__ == "__main__":
    unittest.main()
