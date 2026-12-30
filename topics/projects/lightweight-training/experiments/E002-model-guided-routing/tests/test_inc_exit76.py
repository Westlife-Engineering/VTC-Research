"""Synthetic checks for the post-hoc exit76 replay. No GPU, model or disk fixtures."""
import unittest

import numpy as np

from e002 import inc_exit76 as ex


class Exit76(unittest.TestCase):
    def test_median_ties_continue_but_gate_ties_do_not_alarm(self):
        self.assertEqual(ex.decision(1,1,True,2,2), (1,0))
        self.assertEqual(ex.decision(0,1,True,3,2), (0,0))
        self.assertEqual(ex.decision(0,1,False,3,2), (1,1))

    def grade(self, v=1, n=1, typ=True, loc="left", route="fixed76", normal_valid=True):
        scores = dict(product="a",batch="b",camera="c",code="QS",bin="tiny",
                      support_view="s",g16_v=v,g16_n=n,t10=2,v=3,n=5)
        row = dict(N_type="0",N_type_truth="B",N_type_pred="A" if normal_valid else "",
                   V_type="1" if typ else "",V_type_truth="C" if typ else "",V_type_pred="C" if typ else "")
        arm = ex.ROUTES[route]
        answers, votes, truth = {}, {}, {}
        for side in ("V","N"):
            key = ("R1","pid",side)
            votes[key] = "left"
            truth[key+(28,)] = (None,None,loc)
            answers[key+(arm,"binary")] = dict(text=56,generated=3,ties=0,changes=0,valid=True)
            if typ or side=="N":
                answers[key+(arm,"type")] = dict(text=105,generated=2,ties=1,changes=0,
                                                valid=side=="V" or normal_valid)
        return ex.assess(route,"R1","pid",10,{(arm,"pid"):row},answers,votes,truth,scores,1)

    def test_availability_affects_only_followup(self):
        row = self.grade(typ=False)
        self.assertEqual((row["hit"],row["V_type"],row["V_no_type"],row["located"]),(1,0,1,1))
        self.assertIsNone(row["joint"])
        self.assertIsNone(row["type_correct"])
        row = self.grade(loc=None)
        self.assertEqual((row["hit"],row["V_type"],row["type_correct"]),(1,1,1))
        self.assertIsNone(row["joint"])
        self.assertIsNone(row["located"])

    def test_identical_exit_different_budget(self):
        small,large = self.grade(v=0,route="fixed28"),self.grade(v=0)
        for row in small,large:
            self.assertEqual((row["V_calls"],row["V_blocks"],row["V_input"],row["hit"]),(0,16,0,0))
            self.assertEqual((row["N_calls"],row["N_blocks"],row["N_generated"]),(2,32,5))
        self.assertEqual((large["N_visual"],large["N_text"],large["N_input"]),(152,161,313))
        self.assertEqual(large["N_input"]-small["N_input"],96)
        self.assertEqual(self.grade(v=0,route="all20")["V_input"],201)

    def test_normal_invalid_counts_as_error_only_if_alerted(self):
        for n in (0,1):
            row = self.grade(n=n,normal_valid=False)
            self.assertEqual([row[k] for k in ("fp","n_position","n_type_wrong","n_invalid")],[n]*4)

    def test_fixed_denominators_and_pairing(self):
        a, b = np.array([1,0,np.nan]), np.array([0,1,np.nan])
        np.testing.assert_equal(ex.stats.combine(a,b,"joint"),[0,0,np.nan])
        np.testing.assert_equal(ex.stats.combine(a,b,"n_type_wrong"),[1,1,np.nan])
        with self.assertRaises(ValueError):
            ex.stats.combine(a,np.ones(3),"hit")
        with self.assertRaises(ValueError):
            ex.verify(dict(joint=None),dict(joint="0"),["joint"])

    def test_swaps_keep_h24_detection_and_match_same_support(self):
        pair = dict(product="p",camera="c",batch="b",code="QS",bin="tiny")
        short,scores,votes,truth,ref = {},{},{},{},{}
        for s in ex.SUPPORTS:
            votes[s,"p","V"]="left"
            truth[s,"p","V",28]=(None,None,"left")
            for arm,name in [(ex.H,"h24"),(ex.G,"global")]:
                h = int(arm==ex.H)
                short[arm+(".r2" if s=="R2" else ""),"p"]=dict(V_type_truth="A",
                    V_location_truth="B",V_type_pred="A" if h else "B",N_type="1",
                    V_location_pred="A" if h else "B",V_type=str(h),V_location=str(1-h))
                scores[s,"p",arm]=dict(hit10=str(h),fp10="0")
                ref[s,"p",name]=dict(hit=str(h),fp="0",joint=str(h),n_type_wrong="0")
        row = ex.swaps({"p":pair},short,scores,votes,truth,ref)["swap_cases"][0]
        self.assertEqual([row[k] for k in ("HH","HG","HV","GV")],[0,1,1,0])


if __name__=="__main__":
    unittest.main()
