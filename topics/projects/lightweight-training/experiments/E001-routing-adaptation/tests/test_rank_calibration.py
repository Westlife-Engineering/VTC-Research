from pathlib import Path
import os
import unittest

import numpy as np

from lt import rank_calibration as r


class RankCalibration(unittest.TestCase):
    def test_posthoc_order(self):
        from lt.rank_posthoc import comparisons
        c = comparisons()
        self.assertEqual(c["order_interaction"],c["original_repeat"]+c["stratified_repeat"])
        self.assertEqual(c["wide-global_interaction"],c["wide-global_at_wide"]+c["wide-global_at_global"])
        self.assertEqual(c["order_interaction"],("original.64.wide","repeat.64.wide",
                                                "stratified.64.wide","stratrepeat.64.wide"))

    def test_cells(self):
        for phase,n in (("Q1",8),("Q3",16),("Q3b",12)):
            cells = {k:v for j in r.jobs(phase).values() for k,v in r.cells(j).items()}
            self.assertEqual(len(cells),n)
            contrasts = r.comparisons(phase)
            coef = r.transform(list(cells),contrasts)
            np.testing.assert_allclose(coef.sum(1),0)
            if phase=="Q3b":
                self.assertEqual(cells["wide.64.wide"],"q3_wide/wide")
                self.assertEqual(cells["wide.64.div"],"q3b_wide_64/div")
                self.assertEqual(contrasts["wide_interaction"],
                                 ("wide.16.wide","wide.64.wide","wide.16.div","wide.64.div"))
            if phase=="Q3":
                self.assertEqual(contrasts["wide-full_diagonal"],("wide.64.wide","full.256.full"))

    def test_thresholds(self):
        values = np.arange(480)
        base = np.column_stack([values,values//10,np.zeros(480)])
        w = np.array([[1]*480,[2]*240+[0]*240])
        for pct in (5,10):
            threshold = r.thresholds(base,w,pct)
            for j in range(len(w)):
                expanded = np.repeat(base,w[j],axis=0)
                idx = 480*(100-pct)//100-1
                np.testing.assert_array_equal(threshold[j],np.sort(expanded,axis=0)[idx])
                self.assertTrue(np.all((expanded>threshold[j]).sum(0)<=480*pct//100))
            self.assertEqual(threshold[0,0],455 if pct==5 else 431)

    def test_weights(self):
        w = np.array([[1,1,1],[2,1,0],[0,0,3]])
        x = np.array([[0,1],[1,1],[0,0]],bool)
        fixed = r.weighted(x,w)
        np.testing.assert_allclose(fixed,[[1/3,2/3],[1/3,1],[0,0]])
        dynamic = np.repeat(x[None],3,axis=0)
        dynamic[-1,2,0] = 1
        refit = r.weighted(dynamic,w)
        np.testing.assert_allclose(refit[:-1],fixed[:-1])
        np.testing.assert_allclose(refit[-1],[1.,0.])

    def test_matched(self):
        rows = [dict(category=p,camera=c,support_view_ids=[s],visibility=v) for p,c,s,v in
                (("p","x","s","visible"),("p","x","s","normal"),("p","x","s","invisible"),
                 ("p","y","s","normal"),("p","x","t","normal"),("q","x","s","normal"))]
        self.assertEqual(r.pairs(rows).tolist(),[[0,1],[0,2]])

    @unittest.skipUnless(os.environ.get("Q_RANK_TEST")=="1","open Q manifests, fabricated letter bias")
    def test_literal_bias(self):
        panels = r.cs.load_panels(Path(os.environ["LT_ROOT"])/"manifests",r.PANELS,1,[])
        p = {}
        for name,rows in panels.items():
            p[name] = {}
            for row in rows:
                q = row["questions"]["vis"]
                p[name][q["question_id"]] = dict(question_id=q["question_id"],pred="A",
                    logits=[3.,1.],option_order=[q["option_ids"][l] for l in q["letters"]])
        rows,z,y = r.align(panels,[p,p])
        self.assertEqual(len(r.pairs(rows[:384])),296)
        np.testing.assert_array_equal(z[:,:,2],0.)
        np.testing.assert_array_equal(z[:,:,3],2.)
        np.testing.assert_array_equal(z[:,:,4],-2.)
        tables = r.analyze(rows,z,y,["a","b"],{"diff":("a","b")},30,3)
        self.assertTrue(all(v["value"]==0 for v in tables["effects"]))
        self.assertTrue(all(v["value"]==.5 for v in tables["levels"]
                            if v["mode"]=="mean" and v["metric"] in ("auc","pair_auc")))
        self.assertTrue(all(v["value"]==0 for v in tables["levels"] if v["metric"]=="alarm"))

    @unittest.skipUnless(os.environ.get("Q_RANK_TEST")=="1","registered Q1")
    def test_registered_Q1(self):
        root = Path(os.environ["LT_ROOT"])
        panels,labels,pred,_ = r.collect(root,"Q1")
        rows,z,raw = r.align(panels,pred)
        check = r.analyze(rows,z,raw,labels,r.comparisons("Q1"),50,20261228)
        for v in check["effects"]:
            if v["panel"]!="pooled" or v["mode"]!="mean" or v["name"]!="map_interaction":
                continue
            if v["metric"]=="pair_auc" and v["subset"]=="both":
                self.assertAlmostEqual(v["value"],26/296)
            if v["metric"]=="alarm" and v["subset"]=="visible" and v["target"]==5:
                self.assertAlmostEqual(v["value"],23/192)
        for pct in (5,10):
            expected = np.sort(z[384:,:,2],axis=0)[480*(100-pct)//100-1]
            for v in check["levels"]:
                if v["mode"]=="mean" and v["metric"]=="alarm" and v["target"]==pct:
                    j = labels.index(v["name"])
                    pos = [i for i,row in enumerate(rows[:384]) if row["visibility"]==v["subset"]
                           and v["panel"] in (row["panel"],"pooled")]
                    self.assertAlmostEqual(v["value"],np.mean(z[pos,j,2]>expected[j]))
