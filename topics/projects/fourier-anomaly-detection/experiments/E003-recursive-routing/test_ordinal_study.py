"""D143. Paired counts, missing controls and signed interaction sums."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from test_anchor_dose_stats import sample, cal, example
from test_ordinal_grid import saturating
import ordinal_study as study


class Studies(TestCase):
    def test_denominator_and_direction_replay(self):
        items=[]
        for product in ("x","y"):
            items += cal(product)
            items += [sample(product,k,flip=(k==2),group=k//2,fail=(k==3)) for k in range(4)]
            items += [example(product,4,"normal"),sample(product,5,hits=(0,0,1))]
        stats=study.prior.analyze(items,reps=101)
        for r in items:
            r["swaps"].reverse()
        old={(r["dataset"],r["donor"]):r for r in stats["effects"]
             if r["group"]=="hit" and r["component"]=="interaction"}
        with patch.object(study,"COUNTS",{"D":6}):
            (d,p,l,x,w,h),=study.collect(items[::-1],101,42)
        self.assertEqual(x.shape,(2,6,5,3))
        self.assertTrue(np.array_equal(w[:,0],w[:,1]))
        out={k:[] for k in study.TABLES}
        self.assertEqual(study.summarize(out,d,p,l,x,w,old,lambda:None,True),36)
        self.assertEqual(len(out["rates"]),3*4*10)
        self.assertEqual(len(out["partition"]),3*2*4)
        for row in out["partition"]:
            self.assertAlmostEqual(row["all"],row["inside"]+row["outside"])
            self.assertGreaterEqual(row["all_absolute"],abs(row["all"]))

    def test_joint_counts_are_paired(self):
        g=np.tile(saturating(),(2,4,1,1))
        g[0,:2,0]=[0,-1,0]
        g[1,1:3,0]=[0,-1,0]
        w=np.ones((6,4),int)
        out={k:[] for k in study.TABLES}
        with patch.object(study,"decompose"):
            study.summarize(out,"D",["x","y"],np.array(list("xxyy")),g,w,
                            {("D",0):{},("D",1):{}},lambda:None,False)
        for r in out["rates"]:
            if r["measure"]=="incompatible":
                self.assertEqual(r["count"],{"0":2,"1":2,"both":1,"either":3}[r["donor"]])
                if r["donor"]=="both":
                    self.assertEqual((r["omit_min"],r["omit_max"]),(0.,50.))
            if r["measure"] in ("four","score_only","shift_only"):
                self.assertEqual(r["count"],0)

    def test_config(self):
        x=study.config("D143")
        self.assertEqual(x["parents"][-2:],["R142a","D142j"])
        self.assertNotIn("R142",x["parents"])
        self.assertEqual(x["samples"],["A","calibration"])
        self.assertEqual(x["radii"],["1/65536","1/16","1/8"])
