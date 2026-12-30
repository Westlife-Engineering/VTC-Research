import unittest

import numpy as np

from e002.inc_cascade_outcomes import assess, both, stats, ROUTES


class CascadeOutcomes(unittest.TestCase):
    def test_two_supports(self):
        a=np.array([1.,1,0,np.nan])
        b=np.array([1.,0,1,np.nan])
        np.testing.assert_equal(both(a,b,False), [1.,0,0,np.nan])
        np.testing.assert_equal(both(a,b,True), [1.,1,1,np.nan])
        with self.assertRaises(AssertionError):
            both(a,np.zeros(4),False)

    def test_conditional_metric(self):
        a=np.array([np.nan,1.,0,0])
        b=np.array([np.nan,0.,0,1])
        w=np.array([[1,1],[1,1],[2,0],[0,2]])
        r=stats(a,b,np.array([0,0,1,1]),w)
        self.assertEqual((r["n"],r["gained"],r["lost"],r["up"],r["down"]),(3,1,1,1,1))
        self.assertEqual(r["contrast"],0.)
        self.assertLess(r["lo"],0.)
        self.assertGreater(r["hi"],0.)

    def test_missing_label_not_a_gate(self):
        common=dict(product="a",batch="b",code="QS",full10="1",type_available="1",
                    location_available="1",binary_call="1",original_t10="1",type_call="1",
                    query_blocks="32",visual_rows="56",type_correct="1")
        v=dict(common,type_available="0",type_call="0",type_correct="0",visual_rows="28",
               located="1",joint="0")
        grade=dict(common,V_type_truth="",V_location_truth="D",N_type="1",camera="C5",bin="tiny")
        d=dict(common,alarm="1",fp="1",located="1")
        z=assess("R1","pair",ROUTES[0],(v,common),grade,d)
        self.assertEqual((z["hit"],z["located"],z["type_correct"],z["joint"]),(1,1,None,None))
        self.assertEqual((z["V_type"],z["V_no_type"],z["N_visual"]),(0,1,56))
        # A skipped observation has no text/image rows, but still pays 16 vision blocks.
        v.update(binary_call="0",query_blocks="16",original_t10="0",visual_rows="0",located="0")
        z=assess("R1","pair",ROUTES[0],(v,common),grade,d)
        self.assertEqual((z["hit"],z["V_blocks"],z["V_visual"]),(0,16,0))
        with self.assertRaises(AssertionError):
            assess("R1","pair",ROUTES[0],(dict(v,located="1"),common),grade,d)
