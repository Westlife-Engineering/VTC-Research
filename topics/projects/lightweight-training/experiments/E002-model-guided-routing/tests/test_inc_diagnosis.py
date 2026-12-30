"""Invariants for preserving the non-location gate and pairing successes."""
import unittest

from e002.inc_diagnosis import GEOMETRY, NONE, QUADS, compare, orient, summarize


class Cases(unittest.TestCase):
    def test_native_none_kept_even_with_correct_geometry(self):
        geo = {("R1","p",s,k):QUADS[2] for k in GEOMETRY for s in ("N","V")}
        native = {("R1","p","a"):dict(N_location="1",V_location="0",N_location_truth="B",
                  V_location_truth="C",N_location_pred="B",V_location_pred="B")}
        template = dict(product="x",camera="c",menu={"B":NONE,"C":QUADS[2]},area_bin="a",defect_code="t")
        questions = {("p",role):dict(template,truth_semantic=t,truth_letter=k)
                     for role,t,k in (("visible",QUADS[2],"C"),("normal",NONE,"B"))}
        result, proof = orient(native,geo,questions,{"p":{"batch":"one"}})
        self.assertEqual(len(result), 2)
        for item in proof:
            self.assertEqual(item["vote"], NONE)
            self.assertEqual(item["forced"], QUADS[2])
        native["R1","p","a"]["V_location_truth"]="B"
        with self.assertRaises(AssertionError):
            orient(native,geo,questions,{"p":{"batch":"one"}})

    def test_cancelled_changes(self):
        z = compare([1,0,1,0],[0,1,1,0],["x","x","y","y"])
        self.assertEqual((z["net"],z["saved"],z["lost"],z["lo_pp"],z["hi_pp"]), (0,1,1,0,0))

    def test_excluded_location_retains_alarm(self):
        a = dict(policy="batch",support="R1",arm="a",method="m",target=10,
                 alarm=1,fp=1,fp_position=1,fp_native=0,fp_invalid=0,located=1,type_correct=1,
                 raw_loc=0,gated_loc=1,raw_joint=0,gated_joint=1,located_joint=1)
        b = dict(a,located=None,raw_loc=None,gated_loc=None,raw_joint=None,
                 gated_joint=None,located_joint=None)
        z, = summarize([a,b])
        self.assertEqual((z["alarm_n"],z["fp_position"],z["located_n"],z["located_saved"]), (2,2,1,1))
