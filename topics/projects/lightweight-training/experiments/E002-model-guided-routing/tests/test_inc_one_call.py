"""In-memory tests for T7. No access to real cohorts."""
import unittest

import numpy as np

from e002 import inc_one_call as t


def answer(x, state="correct", text=105):
    return dict(score=x, correct=int(state == "correct"), state=state, pred=None, truth="A",
                none="E", text=text, steps=2, tie=0, changed=0)


def fold():
    return dict(g16_mean=1., g16_sd=2., g16_median=2., m_mean=0., m_sd=1., t_mean=2.,
                t_sd=4., mg_cut10=1., tg_cut10=1., t_cut10=3., g_cut10=4., m_cut10=1.)


class TestOneCall(unittest.TestCase):
    def test_original_menu_and_exact_none(self):
        menu = {"A":t.NONE,"B":"ZW","C":"QS"}
        self.assertEqual(t.type_margin({"A":-5,"B":-4,"C":-9},menu),(1,"A"))
        self.assertEqual(t.type_margin({"A":-4,"B":-4,"C":-9},menu),(0,"A"))
        with self.assertRaises(ValueError):
            t.type_margin({"A":0,"B":2},menu)
        with self.assertRaises(ValueError):
            t.type_margin({"A":2,"B":0,"C":np.nan},menu)

    def test_median_equality_strict_cut_and_no_retarget(self):
        b,y = answer(9,text=56),answer(4)
        z = t.action("fixed_one",10,fold(),2,b,y)
        self.assertEqual((z["margin"],z["alarm"],z["calls"],z["input"]),(1,0,1,133))
        y["score"] += .01
        self.assertEqual(t.action("fixed_one",10,fold(),2,b,y)["alarm"],1)
        y["score"] = 99
        z = t.action("fixed_one",10,fold(),1,b,y)
        self.assertEqual((z["base"],z["alarm"],z["calls"],z["blocks"]),(1,0,0,16))
        self.assertEqual(t.action("all_one",10,fold(),1,b,y)["alarm"],1)
        self.assertEqual(t.action("fixed28",10,fold(),2,b,y)["input"],217)
        self.assertEqual(t.action("g16",10,fold(),4,b,y)["calls"],0)
        self.assertEqual(t.action("g16",10,fold(),5,b,y)["calls"],1)

    def test_fallback_without_type_and_no_extra_call(self):
        b = answer(1,text=56)
        z = t.action("fixed_one",10,fold(),2,b,None)
        self.assertEqual((z["fallback"],z["score"],z["alarm"],z["type"],z["input"]),(1,"mg",1,0,84))
        self.assertEqual(t.action("fixed_one",10,fold(),1,b,None)["fallback"],0)
        self.assertEqual(t.action("all_t",10,fold(),2,b,None)["alarm"],0)
        self.assertEqual(t.action("fixed28",10,fold(),2,b,None)["input"],84)

    def test_alarms_do_not_repair_invalid_or_none(self):
        b = answer(-10,text=56)
        inputs = {"V":(b,answer(-1,"none"),"UL"), "N":(b,answer(7,"invalid"),t.NONE)}
        g, vote = {"V":6,"N":2}, {"V":"UL","N":"LR"}
        r = t.assess("fixed_one",10,fold(),g,inputs,vote)
        self.assertEqual((r["hit"],r["located"],r["v_none"],r["joint"]),(1,1,1,0))
        self.assertEqual((r["fp"],r["n_type_wrong"],r["n_invalid"],r["n_concrete"]),(1,1,1,0))
        inputs["V"] = b,answer(10),None
        r = t.assess("fixed_one",10,fold(),g,inputs,vote)
        self.assertEqual((r["hit"],r["type_correct"],r["located"],r["joint"]),(1,1,None,None))
        inputs["V"] = answer(1),None,"UL"
        r = t.assess("fixed_one",10,fold(),g,inputs,vote)
        self.assertEqual((r["hit"],r["V_no_type"],r["joint"],r["located"]),(1,1,None,1))

    def test_cross_support_logic_and_eligibility(self):
        x = {k:np.arange(2,dtype=float) for k in t.METRICS}
        y = {k:np.ones(2) for k in x}
        for r in (x,y):
            r["joint"][1] = np.nan
        a = t.both(x,y)
        self.assertEqual(a["hit"].tolist(),[0,1])
        self.assertEqual(a["n_type_wrong"].tolist(),[1,1])
        self.assertTrue(np.isnan(a["joint"][1]))
        x["joint"][1] = 0
        with self.assertRaises(ValueError):
            t.both(x,y)

    def test_screen_limits(self):
        for metric,limit,meets in (("hit",-.02,1),("hit_QS",-.05,1),("joint",0,1),
                                   ("fp",.01,1),("calls",0,0),("input",0,0)):
            report = t.screen(dict(metric=metric,contrast=limit,lo=limit-.01,hi=limit+.01))
            self.assertEqual((report["point_meets"],report["interval"]),(meets,"crosses"))

    def test_duplicate_key_refused(self):
        with self.assertRaises(ValueError):
            t.index([dict(id="p"),dict(id="p")],"id")


if __name__ == "__main__":
    unittest.main()
