"""Synthetic checks for DScale5b event times, comparators and paired aggregation."""
import unittest

import numpy as np

from lt import large_anchor as la


def synthetic():
    g = np.array([0,1,1,2,3,4,5])
    # A common trend in each arm plus a lasting change at the actual revisit.
    data = np.zeros((6, len(g), 2, 4))
    for t in range(6):
        data[t,:,0,:] = t
        data[t,:,1,:] = 2*t
        for i,k in enumerate(g):
            if 0 < k <= t:
                data[t,i,0,:] -= k
                data[t,i,1,:] -= .25
    w = np.ones((4,len(g)))
    w[1,2] = 0   # one piece removed
    w[2,1:3] = 0 # missing first cohort
    w[3,-1] = 0  # missing last control
    return data,g,w


class TimingTest(unittest.TestCase):
    def test_boundaries_and_mismatched_camera(self):
        q = {f:dict(prompt=f, option_ids={}, semantic_answer=1) for f in la.FIELDS}
        base = [dict(group_id=i, object_id=i, category="a", visibility="normal", code="none",
                     support_group_ids=[-1], questions=q, camera="C1", support_view_ids=["v1"])
                for i in range(3841)]
        alt = [dict(r,camera="C2",support_view_ids=["v2"]) for r in base[:-1]]
        g = la.groups(base,base[:-1],alt,len(base))
        self.assertEqual(g[[0,767,768,1536,2304,3072,3839,3840]].tolist(),[1,1,2,3,4,5,5,0])
        for key in ("code","category","object_id","group_id","visibility"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                la.groups(base,base[:-1],[dict(alt[0], **{key:"wrong"})]+alt[1:],len(base))

    def test_windows(self):
        self.assertEqual(la.windows("at",5),(4,5,5))
        self.assertEqual(la.windows("before",2),(0,1,2))
        self.assertEqual(la.windows("through_next",3),(2,4,4))
        for p,g in (("at",0),("before",1),("through_next",4)):
            with self.assertRaises(ValueError):
                la.windows(p,g)

    def test_weighting_and_missing_draws(self):
        data,g,w = synthetic()
        n,x = la.estimates(data,g,w,"at","future")["pooled"]
        self.assertEqual(n.tolist(),[5,4,3,5])
        self.assertAlmostEqual(x[0,0,0,0]-x[0,1,0,0], -11/5)
        self.assertAlmostEqual(x[1,0,0,0]-x[1,1,0,0], -10/4)
        self.assertFalse(np.isfinite(x[2:]).all(axis=(1,2,3)).any())
        self.assertEqual(x[0,0,1,0]-x[0,1,1,0], -.25)

    def test_anticipation_and_persistence(self):
        data,g,w = synthetic()
        for compare in ("future","never"):
            _,pre = la.estimates(data,g,w,"before",compare)["pooled"]
            np.testing.assert_array_equal(pre[0,0], pre[0,1])
            _,post = la.estimates(data,g,w,"through_next",compare)["pooled"]
            self.assertAlmostEqual(post[0,0,0,0]-post[0,1,0,0], -7/4)

    def test_future_omits_current_and_next(self):
        data,g,w = synthetic()
        data[2,g==2,0,:] += 100
        _,x = la.estimates(data,g,w,"through_next","future")[1]
        self.assertEqual(x[0,1,0,0],2)
        data[1,g==2,0,:] += 200
        _,x = la.estimates(data,g,w,"before","future")[2]
        self.assertEqual(x[0,1,0,0],1)

    def test_gap_sign_and_fifth_raw(self):
        data,g,w = synthetic()
        rows = [r for r in la.report("net",g,w,data) if r["field"]=="ce"]
        main, = [r for r in rows if r["g"]=="pooled" and r["control"]=="future" and r["period"]=="at"]
        self.assertAlmostEqual(main["gap"], -11/5+.25)
        self.assertEqual(main["valid"], 1)
        last, = [r for r in rows if r["g"]==5]
        self.assertEqual(last["control"], "none")
        self.assertEqual(last["gap"], -5.75)
        self.assertIsNone(last["replay_ref"])

    def test_block_pairing(self):
        w = la.paired_draws(["a","a","b","c"])
        self.assertEqual(w.shape,(2001,4))
        np.testing.assert_array_equal(w[:,0], w[:,1])
        np.testing.assert_array_equal(w[:,1:].sum(axis=1), np.full(2001,3.))

    def test_sensitivity_keeps_the_same_comparators(self):
        data,g,w = synthetic()
        # The second cohort is not an eligible control for the first cohort's
        # two-window diagnostic, including its matched one-window comparison.
        data[1,g==2,0,:] += 200
        checks = {(r["period"],r["check"]):r for r in la.sensitivity("test",g,w,data)}
        self.assertEqual(checks["through_next","minus_same_groups_at"]["gap"], 0.)
        self.assertEqual(checks["at","fixed_counts"]["valid"], 1)
        self.assertEqual(checks["at","fixed_counts"]["gap"], checks["at","fixed_counts"]["lo"])
