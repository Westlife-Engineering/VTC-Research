"""D103 synthetic references. No study runner, model or manifests."""
from itertools import combinations
import unittest

import numpy as np

import normal_exchange as e


def row(group,role="A",label=0):
    return dict(group_id=group,role=role,label=label)


def brute(scores,z):
    a = scores[z]
    c = scores[~z]
    t = np.sort(c,axis=0)[(19*len(c)+19)//20-1]
    return (a>t).sum(0)


class TestExchange(unittest.TestCase):
    def test_whole_groups_and_locks(self):
        rows = [row("a"),row("a"),row("b","calibration"),row("b","calibration"),
                row("c"),row("c",label=1),row("d",label=1),
                row("e"),row("f","calibration"),row("g","calibration"),
                row("k"),row("k"),row("k")]
        ix,a,strata,info = e.layout(rows)
        self.assertEqual(ix.tolist(),[0,1,2,3,4,7,8,9,10,11,12])
        self.assertEqual(sum(r["movable_a"] for r in info),3)
        self.assertEqual(sum(r["movable_cal"] for r in info),4)
        self.assertEqual(sum(r["mixed_normal"] for r in info),1)
        self.assertEqual(sum(r["anomaly_only_groups"] for r in info),1)
        draws = e.draw(a,strata,np.random.default_rng(42),256)
        self.assertTrue((draws[:,0]==draws[:,1]).all())
        self.assertTrue((draws[:,2]==draws[:,3]).all())
        self.assertTrue((draws[:,0]!=draws[:,2]).all())
        self.assertTrue(draws[:,4].all())
        self.assertTrue(draws[:,8:].all())
        self.assertTrue((draws[:,5:8].sum(1)==1).all())
        self.assertEqual(len(set(map(tuple,draws))),6)
        # The anomalous members' values never enter the normal statistic.
        matrix = np.arange(len(rows)*len(e.ARMS),dtype=float).reshape(len(rows),-1)
        matrix[[5,6]] = np.nan
        counts,base,_ = e.simulate(rows,matrix,np.random.default_rng(42),256,256)
        expected = [brute(matrix[ix],q) for q in [a,*draws]]
        np.testing.assert_array_equal(counts,expected)
        self.assertEqual(base[0]["n"],7)
        self.assertEqual(base[0]["groups"],4)
        self.assertEqual(base[0]["cal_n"],4)

    def test_all_role_assignments_against_sort(self):
        rng = np.random.default_rng(23)
        for n in (1,19,20,21,39,40):
            scores = rng.integers(-2,5,size=(n+2,5)).astype(float)
            scores[:,0] = np.arange(n+2)
            scores[:,1] = 0.
            scores[:,2] = -scores[:,0]
            scores[:,3] = np.where(scores[:,3]>0,1.,np.nextafter(1.,0.))
            choices = list(combinations(range(n+2),2))
            z = np.zeros((len(choices),n+2),bool)
            for group,ix in zip(z,choices):
                group[list(ix)] = True
            count = e.score(scores,z,np.argsort(-scores,axis=0))
            np.testing.assert_equal(count,np.stack([brute(scores,v) for v in z]))
            self.assertTrue((count[:,1]==0).all())

    def test_changed_groups_and_reference_pair(self):
        rows = [row("g"),row("g"),row("v"),row("c","calibration")]
        scores = np.zeros((4,len(e.ARMS)))
        scores[:,0] = [1.,0.,1.,0.]
        scores[:,1] = [0.,1.,1.,0.]
        counts,obs,_ = e.simulate(rows,scores,np.random.default_rng(42),17,8)
        table = e.rollup(counts,obs)
        self.assertEqual(table[1]["both_fp"],1)
        self.assertEqual(table[1]["arm_only"],1)
        self.assertEqual(table[1]["p61_only"],1)
        self.assertEqual(table[1]["changed_groups"],1)
        self.assertEqual(table[1]["gap_observed"],0)
        self.assertEqual(table[2]["gap_observed"],-2)
        self.assertNotIn("gap_observed",table[0])

    def test_tail_ties_and_holm(self):
        # 1 of 5 replicates equals the observed count, 0 exceed it.
        out = e.statistic(np.array([3,0,1,2,3,2]),"",True)
        self.assertEqual(out["p_less"],1)
        self.assertEqual(out["p_greater"],2/6)
        self.assertEqual(out["p_two"],4/6)
        self.assertEqual(e.statistic(np.zeros(7,int),"",True)["p_two"],1)
        p = {"a":.01,"b":.04,"c":.0101,"d":.96}
        self.assertEqual(e.holm(p),{"a":.04,"b":.08,"c":.04,"d":.96})

    def test_aggregate_and_drop_product(self):
        rng = np.random.default_rng(1)
        rows, products = [],[]
        for d in ("VisA","MVTec"):
            for name in ("a","b"):
                i = len(rows)
                rows += [dict(row((d,name,j),"A" if j<2 else "calibration"),
                              dataset=d,product=name) for j in range(9)]
                products.append((d,name,np.arange(i,i+2),np.arange(i+2,i+9)))
        scores = rng.normal(size=(len(rows),len(e.ARMS)))
        scores[:,e.ARMS.index(e.PRIMARY)] = scores[:,0]+10.
        results = e.analyze(rows,scores,products,lambda:None,reps=37)
        comp = results["compact"]
        self.assertEqual(len(comp),20)
        self.assertEqual(sum("gap_holm_primary" in r for r in comp),2)
        self.assertEqual(sum("gap_holm_all" in r for r in comp),18)
        for r in comp:
            if r["arm"]==e.PRIMARY:
                self.assertEqual(r["gap_holm_primary"],1.)
                self.assertEqual(r["gap_q975"],0.)
                self.assertEqual(r["permutation_pass_fraction"],1.)
            self.assertEqual(r["n"],4)
        for r in results["leave_one"]:
            kept, = [t for t in results["products"] if t["dataset"]==r["dataset"]
                     and t["arm"]==r["arm"] and t["product"]!=r["omitted"]]
            self.assertEqual(r["fp_observed"],kept["fp"])
            self.assertAlmostEqual(r["fp_mean"],kept["fp_mean"])
            self.assertNotIn("gap_p_two",r)

    def test_bad_groups(self):
        for rows in ([row("a")],[row("a"),row("a","calibration")],
                     [row("a","calibration",1)],[row("a","train")]):
            with self.assertRaises(ValueError):
                e.layout(rows)


if __name__=="__main__":
    unittest.main()
