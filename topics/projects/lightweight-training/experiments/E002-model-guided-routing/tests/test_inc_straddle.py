"""Offline synthetic checks of N3, including the two orders of conditioning."""
from itertools import product
import unittest

import numpy as np

from e002 import inc_straddle as st


def case(i, contrast, score, p="toy", cam="C1", code="ZW", size="larger", s="R1"):
    scores = {k:score for k in st.SIGNALS}
    scores.update(contrast=contrast, ffull=(0.,0.))
    return dict(pair_id=f"{p}-{cam}-{i}", product=p, camera=cam, support=s,
                bin=size, code=code, scores=scores, cuts=dict.fromkeys(st.SIGNALS,1.))


def find(tables, signal="f28", **kwargs):
    key = dict(signal=signal, subset="all", fixed="V", support="R1", matching="all")
    key.update(kwargs)
    row, = [z for z in tables["straddle-main"] if all(z[k]==v for k,v in key.items())]
    return row


class Straddle(unittest.TestCase):
    def test_strict_sides_ties_and_cuts(self):
        x = st.aggregate([case(0,(2.,1.),(1.,1.)), case(1,(4.,3.),(5.,2.)),
                          case(2,(0.,2.),(3.,0.))])
        # Only V0 straddles, N2 ties on contrast. V0 and N0 both exactly at cut.
        r = find(x)
        self.assertEqual((r["fixed_n"],r["partners"],r["span"]),(1,2,2.))
        self.assertEqual((r["win_with"],r["win_against"],r["gap"]),(.5,0.,.5))
        self.assertEqual((r["hit_with"],r["hit_against"],r["fp_with"],r["fp_against"]),(0,0,0,1))
        d = find(x,"f28-ffull")
        self.assertEqual((d["win_with"],d["win_against"],d["gap"]),(0.,-.5,.5))
        self.assertEqual(r["draws"],0)
        self.assertNotIn("gap_lo",r)

    def test_partner_reuse_and_nearest_ties(self):
        # V0 and V1 both have the same three partners. Low side N0 and N1 tie.
        x = st.aggregate([case(2,(0.,3.),(0.,3.)),case(1,(2.,1.),(2.,4.)),
                          case(0,(2.,1.),(2.,0.))])
        r = find(x)
        self.assertEqual((r["fixed_n"],r["max_uses_with"],r["max_weight_with"]),(2,2,.5))
        self.assertEqual((r["edges_with"],r["edges_against"],r["partners"]),(4,2,3))
        self.assertEqual((r["win_with"],r["win_against"],r["gap"]),(.5,0.,.5))
        near = find(x,matching="nearest")
        self.assertEqual((near["partners"],near["max_weight_with"],near["gap"]),(2,1.,1.))

    def test_fixed_n_and_defect_subset(self):
        # N0's original V0 is QS. Removing V0 must not remove N0.
        x = st.aggregate([case(0,(2.,2.),(1.,1.),code="QS"),case(1,(3.,6.),(3.,1.)),
                          case(2,(1.,0.),(0.,2.))])
        r = find(x,fixed="N",subset="no_qs")
        self.assertEqual((r["fixed_n"],r["pool_v"],r["pool_n"]),(1,2,3))
        self.assertEqual((r["win_with"],r["win_against"],r["gap"]),(1,0,1))
        self.assertEqual((r["hit_with"],r["hit_against"],r["fp_with"],r["fp_against"]),(1,0,0,0))

    def test_bootstrap_keeps_cameras_and_items_together(self):
        rows = []
        for p,c,k,rev in [("toy","C1",3,False),("toy","C2",2,False),
                          ("phone_battery","C1",5,True),("third","C1",2,True)]:
            for i in range(k):
                high = (i==0) == rev
                rows.append(case(i,(2.,1. if i==0 else 3.),(2.,4.*high),p=p,cam=c))
        x = st.aggregate(rows)
        r = find(x,"f28-ffull")
        self.assertEqual((r["products"],r["cameras"],r["fixed_n"],r["draws"]),(3,4,12,4000))
        self.assertEqual((r["gap"],r["max_fixed_weight"]),(0.,.125))
        # Sorted products have one negative camera each, followed by two positive.
        w = st.bootstrap(3,4000,42)[1:]
        ci = np.quantile((w@[ -1,-1,2 ])/(w@[ 1,1,2 ]),[.025,.975])
        np.testing.assert_allclose([r["gap_lo"],r["gap_hi"]],ci)
        self.assertAlmostEqual(find(x,subset="no_phone_battery")["gap"],1/3)

    def test_against_independent_loops(self):
        rng = np.random.default_rng(128)
        rows = [case(i,rng.integers(7,size=2),rng.integers(5,size=2)) for i in range(10)]
        out = st.aggregate(rows[::-1])
        for fixed,matching in product(("V","N"),("all","nearest")):
            expected = []
            for a in rows:
                groups = [[],[]]
                for b in rows:
                    v,n = (a,b) if fixed=="V" else (b,a)
                    diff = v["scores"]["contrast"][0]-n["scores"]["contrast"][1]
                    if diff:
                        vm,nm = v["scores"]["f28"][0],n["scores"]["f28"][1]
                        groups[int(diff<0)].append((abs(diff),b["pair_id"],.5+.5*np.sign(vm-nm)))
                if all(groups):
                    expected.append([min(g)[2] if matching=="nearest" else np.mean([q[2] for q in g])
                                     for g in groups])
            r = find(out,fixed=fixed,matching=matching)
            self.assertEqual(r["fixed_n"],len(expected))
            np.testing.assert_allclose([r["win_with"],r["win_against"]],np.mean(expected,axis=0))

    def test_empty_stratum_invalid_scores_and_changing_cuts(self):
        a = case(1,(1.,1.),(0.,1.))
        x = st.aggregate([a])
        self.assertTrue(all(k.startswith("straddle-") and v for k,v in x.items()))
        self.assertNotIn("gap",find(x))
        self.assertEqual(find(x)["fixed_n"],0)
        b = case(2,(3.,2.),(4.,1.))
        b["cuts"]["g16"] = 2.
        for rows in ([],[a,a],[a,b],[case(0,(np.nan,1.),(0.,0.))]):
            with self.assertRaises(ValueError):
                st.aggregate(rows)
