import unittest

import numpy as np

from lt import global_calibration as gc


def fixture():
    panels, preds, vis = {}, {}, {}
    for tag,shift in (("global",2),("wide",0)):
        records, visibility = {}, {}
        for base in ("dev1","dev2","cal"):
            for rev in (False,True):
                name = base + ("_rev" if rev else "")
                panels[name] = []
                visibility[name] = {}
                for i in range(480 if base=="cal" else 192):
                    uid = f"{base}/{i}"
                    group = "normal" if base=="cal" else ("visible","normal","visible","invisible")[i//48]
                    pos = group == "visible"
                    r = dict(group_id=uid,view_id=uid,visibility=group,category=i%24,questions={},mask_pixels=1)
                    for field in gc.FIELDS[:1 if base=="cal" else 3]:
                        qid = f"{name}/{i}/{field}"
                        if field == "vis":
                            ids = ["Yes","No"]
                            values = [shift + (2 if pos else -1),0]
                            truth = ids[0 if pos else 1]
                        else:
                            ids = ["truth","other",gc.NONE]
                            values = [2 if pos else -1,-3,0]
                            truth = ids[0 if pos else 2]
                        if rev:
                            ids.reverse()
                            values.reverse()
                        letters = "ABC"[:len(ids)]
                        r["questions"][field] = dict(question_id=qid,prompt="q",option_ids=dict(zip(letters,ids)),
                                semantic_answer=truth,answer=letters[ids.index(truth)])
                        records[qid] = dict(question_id=qid,pred=letters[np.argmax(values)],option_order=ids,logits=values)
                        if field == "vis":
                            visibility[name][qid] = records[qid]
                    panels[name].append(r)
        for name,(m,_,_) in gc.GRID.items():
            if tag == m:
                preds[name+"/wide"],vis[name+"/wide"] = records,visibility
    return panels, vis, preds


class GlobalCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_weighted_cut(self):
        z = np.arange(480.)
        weights = np.ones((2,480),int)
        weights[1,:240],weights[1,240:] = 2,0
        for pct in (5,10):
            out = gc.gate(z,z,weights,pct,{},[])
            for row,wt in zip(out,weights):
                self.assertEqual((row*wt).sum(),480*pct//100)
        self.assertFalse(gc.gate(np.ones(9),np.ones(480),weights,5,{},[]).any())
        with self.assertRaises(ValueError):
            gc.gate(z,z,weights,5,{},[],dict(threshold=9,cal_alarms=24))

    def test_crossfit_uses_only_other_fold(self):
        rows = np.repeat(["dev1","dev2"],192)
        normal = np.arange(384)%4 == 0
        x = {f+"_margin":np.repeat([0.,1.],192) for f in gc.FIELDS[:3]}
        cuts = []
        g = gc.dev_gates(x,rows,normal,np.ones((2,384),int),5,{},cuts)
        self.assertEqual(len(cuts),6)
        self.assertTrue(all(r["fit_n"] == 48 for r in cuts))
        for v in g.values():
            self.assertFalse(v[:, :192].any())
            self.assertTrue(v[:, 192:].all())

    def test_strict_and_literal_ties(self):
        panels,_,preds = self.data
        a,b = [panels[p][0] for p in ("dev1","dev1_rev")]
        p = dict(preds["ag3_global16_16/wide"])
        for row in (a,b):
            qid = row["questions"]["loc"]["question_id"]
            p[qid] = dict(p[qid],logits=[2,2,2])
        self.assertTrue(gc.answers(a,b,p,"original")["native"])
        for mode in gc.ORDERS:
            self.assertFalse(gc.answers(a,b,p,mode)["strict"])
        self.assertEqual(gc.answers(a,b,p,"mean")["vis_margin"],4.)

    def test_shared_product_weights(self):
        panels,_,_ = self.data
        rows = panels["dev1"]+panels["dev2"]
        dw,cw = gc.sample_weights(rows,panels["cal"],20)
        self.assertTrue((dw.sum(1)==384).all())
        self.assertTrue((cw.sum(1)==480).all())
        np.testing.assert_array_equal(dw[:,:24],cw[:,-24:])
        with self.assertRaises(ValueError):
            gc.sample_weights(rows,panels["cal"][1:],20)

    def test_artificial_alarm_offset_vanishes(self):
        tables = gc.analyze(*self.data,draws=12)
        for x in tables["thresholds"]:
            self.assertEqual(x["fit_n"],480 if x["fit"]=="cal" else 48)
            self.assertEqual(x["fit_alarms"],0)
        for x in tables["effects"]:
            expected = int(x["metric"]=="vis_alarm" and x["subset"]!="visible" and x["method"]=="base")
            self.assertEqual((x["diff"],x["lo"],x["hi"]),(expected,)*3)
            if x["metric"]=="three" and x["subset"]=="visible":
                self.assertEqual(x["global_count"],x["n"])
        for x in tables["change"]:
            if x["metric"]=="vis_alarm" and x["subset"]!="visible":
                self.assertEqual(x["shift"],-1.)
        self.assertTrue(all(x["matched_minus_cross"]==0 for x in tables["budget"]))
