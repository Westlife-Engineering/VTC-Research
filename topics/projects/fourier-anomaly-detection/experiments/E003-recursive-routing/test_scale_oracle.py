"""D127. Synthetic checks only. Sweep actual H translations using exact rational arithmetic."""
import itertools
from fractions import Fraction
import unittest

import numpy as np

import scale_oracle as s


def oracle(x, high, n, y, tiny, ref):
    # Every comparison is constant between successive L/H score coincidences.
    scores = list(map(Fraction.from_float, x.tolist()))
    l, h = ([v for v,g in zip(scores,high) if g == b] for b in (False,True))
    knots = sorted({u-v for u in l for v in h} | {Fraction(0)})
    offsets = knots + [knots[0]-1, knots[-1]+1] + [(a+b)/2 for a,b in zip(knots,knots[1:])]
    attainable = set()
    closest = len(y)+1
    for d in offsets:
        obs = [v+d if g else v for g,v in zip(high,scores)]
        t = sorted(obs[:n])[n-n//20-1]
        hit = np.array([v>t for v in obs[n:]])
        attainable.add(tuple(int(sum(hit[m])) for m in (~y,y,tiny)))
        closest = min(closest, int(sum(hit != ref)))
    skyline = {a for a in attainable if not any(b != a and b[0] <= a[0]
               and b[1] >= a[1] and b[2] >= a[2] for b in attainable)}
    return skyline, closest


class ScaleOracle(unittest.TestCase):
    def verify(self, *args):
        expected, least = oracle(*args)
        front, close, diff, count = s.choices(*args)
        self.assertEqual(expected, {r[:3] for r in front})
        self.assertEqual(diff, least)
        self.assertLessEqual(count, len(args[0])+1)
        for row in front+[close]:
            cert = s.certify(*args, row)
            self.assertLessEqual(cert["cal_over"], cert["cal_cap"])
            self.assertGreater(cert["cal_over"]+cert["cal_equal"], cert["cal_cap"])
        self.assertEqual(cert["mismatch"], least)

    def test_all_gates_binary_ties_and_empty_sides(self):
        for raw in itertools.product((0.,1.), repeat=4):
            for g in itertools.product((False,True), repeat=4):
                self.verify(np.array(raw), np.array(g), 2, np.array([False,True]),
                            np.array([False,True]), np.array([True,False]))

    def test_rank_discontinuity_and_adjacent_floats(self):
        rng = np.random.default_rng(51)
        grid = np.array([-10.,0.,1.,np.nextafter(1.,2.),1e30])
        for n in (1,19,20,21,39,40):
            for _ in range(4):
                y, t, ref = rng.integers(2,size=(3,9)).astype(bool)
                self.verify(rng.choice(grid,n+9), rng.integers(2,size=n+9).astype(bool), n,y,t&y,ref)

    def test_gap_dominance_does_not_prune_closest(self):
        # No H calibration. The best count triple alerts only the high-scored tiny.
        # The closest witness also alerts its lower-scored normal, a dominated triple.
        args = (np.array([4.,3.,1.,2.]), np.array([False,False,True,True]), 2,
                np.array([False,True]), np.array([False,True]), np.array([True,True]))
        self.verify(*args)
        front, close, diff, _ = s.choices(*args)
        self.assertEqual([p[:3] for p in front], [(0,1,1)])
        self.assertEqual(close[:3], (1,1,1))
        self.assertEqual(diff, 0)
        self.assertIn("below:", close[3])
        with self.assertRaises(ValueError):
            s.certify(*args,(0,0,0,close[3]))
        with self.assertRaises(ValueError):
            s.certify(*args,(0,0,0,3.0.hex()+"|"+2.0.hex()))

    def test_joint_and_minimum_slack(self):
        choices = {"A":[(1,5,4,"x"),(0,3,3,"y"),(2,7,3,"z")],
                   "B":[(2,4,3,"a"),(0,2,0,"b")]}
        all_rows = [tuple(u+v for u,v in zip(a[:3],b[:3]))
                    for a,b in itertools.product(*choices.values())]
        for f,t in itertools.product(range(6),range(13)):
            def cost(row):
                return max(row[0]-f,0)+max(t-row[1],0)
            expected = min(all_rows,key=lambda r:(cost(r),-r[2],-r[1],r[0]))
            best, report = s.joint(choices,(f,t,6))
            self.assertEqual(best[:3],expected)
            self.assertEqual(report["min_cost"],cost(expected))
            self.assertEqual(report["max_tiny"],expected[2] if not cost(expected) else None)
            self.assertEqual(report["reaches"],not cost(expected) and expected[2]>=6)
            self.assertEqual(report["max_tp_at_fp"],max((r[1] for r in all_rows if r[0]<=f),default=None))
            self.assertEqual(report["min_fp_at_tp"],min((r[0] for r in all_rows if r[1]>=t),default=None))

    def test_group_controls_and_order(self):
        items = []
        for d,b in (("v","a"),("v","b"),("m","a")):
            for role in ("A","calibration"):
                for i,group in enumerate((0,0,1,1,2)):
                    label = int(role == "A" and i in (0,1,3))
                    items.append(dict(dataset=d,product=b,role=role,id=d+b+role+str(i),
                        group_id=d+b+role+str(group),label=label,tiny=bool(label and i==0),
                        branch="H" if i in (1,2) else "L",
                        ag_random_16=float(i),r69_mad=float(i+label*6)))
        result = s.evaluate(items,draws=9)
        self.assertEqual(result,s.evaluate(items[::-1],draws=9))
        self.assertEqual(len(result["draws"]),22)
        self.assertEqual(len(result["witnesses"]),66)
        for r in result["strata"]:
            self.assertEqual(r["movable"], int(r["size"]==2))
        for r in result["draws"]:
            if r["gate"] == "single":
                self.assertEqual((r["witness_tp"],r["witness_fp"]),(0,0))
                self.assertIsNone(r["max_tiny"])
            else:
                for z in result["witnesses"]:
                    if (z["dataset"],z["gate"],z["draw"]) == (r["dataset"],r["gate"],r["draw"]):
                        self.assertEqual((z["cal_h"],z["query_h"]),(2,2))
        with self.assertRaises(ValueError):
            s.evaluate([*items,items[0]], draws=1)
        invalid = [*items[:-1],dict(items[-1],group_id=items[0]["group_id"])]
        with self.assertRaises(ValueError):
            s.evaluate(invalid,draws=1)

    def test_reject_invalid_labels_or_score(self):
        x = np.ones(3)
        h = np.zeros(3,bool)
        y = np.zeros(1,bool)
        with self.assertRaises(ValueError):
            s.choices(x,h,2,y,~y,y)
        x[1] = np.nan
        with self.assertRaises(ValueError):
            s.choices(x,h,2,y,y,y)


if __name__ == "__main__":
    unittest.main()
