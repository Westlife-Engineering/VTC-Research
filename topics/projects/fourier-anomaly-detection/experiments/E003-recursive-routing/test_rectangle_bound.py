"""Small independent enumerations for the D102o geometry. No study data."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

import rectangle_bound as r


def sky(rows):
    values = set(rows)
    return {v for v in values if not any(
        q!=v and q[0]<=v[0] and q[1]>=v[1] and q[2]>=v[2] for q in values)}


def axis(samples):
    vals = sorted(set(float(v) for v in samples))
    return [vals[0]-1,*vals,*[(a+b)/2 for a,b in zip(vals,vals[1:])],vals[-1]+1]


def enumerate_rectangles(cal,query,y,t):
    # Direct scalar thresholding including open intervals and both outer tails.
    raw = {k:set() for k in ("strict","cap")}
    xy = np.vstack([cal,query])
    for a,b in product(axis(xy[:,0]),axis(xy[:,1])):
        ranks = sorted(min(x-a,z-b) for x,z in cal)
        above = sum(v>0 for v in ranks)
        if above>len(cal)//20:
            continue
        test = [x>a and z>b for x,z in query]
        row = tuple(sum(int(hit and use) for hit,use in zip(test,mask)) for mask in (~y,y,t))
        raw["cap"].add(row)
        if ranks[len(cal)-len(cal)//20-1]==0:
            raw["strict"].add(row)
    return {k:sky(v) for k,v in raw.items()}


class TestRectangles(unittest.TestCase):
    def check_case(self,c,q,labels,tiny):
        cal = np.asarray(c,float)
        xy = np.asarray(q,float).reshape(-1,2)
        y,t = np.array(labels,bool),np.array(tiny,bool)
        expected = enumerate_rectangles(cal,xy,y,t)
        actual = r.rectangles(cal,xy,y,t)
        self.assertEqual(set(actual),set(expected))
        for mode,points in actual.items():
            self.assertEqual(len(points),len(expected[mode]))
            self.assertEqual({v[:3] for v in points},expected[mode])
            for pt in points:
                w = r.certify(cal,xy,y,t,pt,mode)
                self.assertLessEqual(w["cal_strict"],len(cal)//20)
                if mode=="strict":
                    self.assertGreater(w["cal_inclusive"],len(cal)//20)
                self.assertLessEqual(w["x_stop"],len(xy)-pt[0]-pt[1])
                self.assertLessEqual(w["stop_tiny"],w["stop_positive"])
        return actual

    def test_binary_exhaustion(self):
        for cells in product((0.,1.),repeat=10):
            a = np.array(cells).reshape(5,2)
            self.check_case(a[:2],a[2:],[0,1,1],[0,1,0])

    def test_distinct_counts_and_tied_rank(self):
        rng = np.random.default_rng(42)
        for n in (1,19,20,21,39,40,41):
            for _ in range(3):
                c = rng.integers(-2,4,size=(n,2))
                q = rng.integers(-4,5,size=(7,2))
                self.check_case(c,q,[0,0,0,1,1,1,1],[0,0,0,1,0,1,0])
        self.check_case([[0,0]]*20,[],[],[])
        self.check_case([[0,0]]*19+[[1,1]],[[0,0],[1,0],[1,1]],[1,1,1],[0,0,0])

    def test_same_calibration_left_ranks_satisfy_strict(self):
        rng = np.random.default_rng(42)
        for n in (1,19,20,21,39,40,41,80):
            for levels in (1,3,17,1000):
                cal = rng.integers(levels,size=(n,2))
                query = rng.integers(-1,levels+1,size=(20,2))
                def ranks(x):
                    return (cal[:,None,:] < x[None,:,:]).sum(axis=0).min(axis=1)
                k = n//20
                q = np.sort(ranks(cal))[n-k-1]
                cut = np.sort(cal,axis=0)[q]
                self.assertLessEqual(int((cal>cut).all(axis=1).sum()),k)
                self.assertGreater(int((cal>=cut).all(axis=1).sum()),k)
                np.testing.assert_equal(ranks(query)>q,(query>cut).all(axis=1))

    def test_only_one_coordinate_appears_in_calibration(self):
        case = self.check_case([[1,10]],[[2,1],[2,2]],[0,1],[0,1])
        pt, = case["strict"]
        self.assertEqual(pt[:3],(0,1,1))
        self.assertEqual(tuple(map(float.fromhex,pt[3].split("|"))),(1.,1.))
        case = self.check_case([[1,10]],[[2,-1]],[1],[1])
        self.assertIn("|below:",case["strict"][0][3])

    def test_relaxation_can_change_feasibility(self):
        case = self.check_case([[0,0]],[[1,1],[2,2]],[0,1],[0,1])
        self.assertEqual(case["strict"][0][:3],(1,1,1))
        self.assertEqual(case["cap"][0][:3],(0,1,1))

    def test_exact_float_neighbors(self):
        # No representable gap is required. An arbitrary real threshold in the
        # gap can be replaced by its left endpoint.
        hi = np.nextafter(1.,2.)
        self.assertLess(Fraction.from_float(1.),Fraction.from_float(float(hi)))
        c = np.array([[1.,1.]])
        q = np.array([[1.,hi],[hi,1.],[hi,hi]])
        labels = np.array([False,False,True])
        actual = r.rectangles(c,q,labels,labels)
        self.assertEqual(actual["strict"][0][:3],(0,1,1))
        with self.assertRaises(ValueError):
            r.rectangles(c,q*np.nan,labels,labels)
        with self.assertRaises(ValueError):
            r.rectangles(c[:0],q,labels,labels)
        with self.assertRaises(ValueError):
            r.rectangles(c,q,labels,~labels)

    def test_path_against_all_grid_cells(self):
        rng = np.random.default_rng(84)
        for n in (1,7,19,20,55):
            x,y = rng.integers(1,13,size=(2,n))
            s = r._suffix(x,y,14,13)
            grid = set()
            for i,j in product(range(15),range(14)):
                strict = int(((x>i)&(y>j)).sum())
                self.assertEqual(s[i,j],strict)
                if strict<=n//20<int(((x>=i)&(y>=j)).sum()):
                    grid.add((i,j))
            self.assertEqual(set(zip(*r.strict_path(s,n//20))),grid)

    def test_joint_by_enumeration(self):
        opt = {"b":[(1,3,2,"b0"),(2,5,1,"b1")],
               "a":[(0,1,1,"a0"),(2,5,3,"a1")]}
        legal = {tuple(sum(v[i] for v in rows) for i in range(3))
                 for rows in product(*opt.values())}
        for caps in ((1,3,2),(2,6,3),(0,1,1),(4,11,5),(4,7,5)):
            f,p,t = caps
            best,front,meta = r.joint(opt,caps)
            expected = [v for v in legal if v[0]<=f and v[1]>=p]
            self.assertEqual(bool(meta["feasible"]),any(v[2]>=t for v in expected))
            if expected:
                self.assertEqual(best[:3],max(expected,key=lambda v:(v[2],v[1],-v[0])))
            self.assertEqual({v[:3] for v in front},sky(v for v in legal if v[0]<=max(f,1)))
            picks = [next(v for v in opt[name] if v[3]==w) for name,w in best[3].items()]
            self.assertEqual(best[:3],tuple(sum(v[i] for v in picks) for i in range(3)))

    def test_report_with_failure_witness(self):
        q = np.array([[1.,1.],[2.,2.]])
        m = np.array([False,True])
        samples = {"abc":(np.zeros((1,2)),q,m,m)}
        local = {"abc":r.rectangles(*samples["abc"])}
        tables = defaultdict(list)
        r.report("x","y","db",local,samples,(0,1,1),tables)
        self.assertEqual([v["status"] for v in tables["compact"]],["fp_floor","pass"])
        self.assertEqual(len(tables["witnesses"]),2)
        self.assertEqual(sum(row["chosen"] for row in tables["fronts"]),2)


if __name__ == "__main__":
    unittest.main()
