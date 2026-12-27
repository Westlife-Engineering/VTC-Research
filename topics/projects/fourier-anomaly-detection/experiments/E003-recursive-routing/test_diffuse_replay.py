from dataclasses import replace
import unittest
from itertools import product

import diffuse_replay as g
import diffuse_effects as d
from impact import Value
from stage_diffuse import design


class TestDiffuse(unittest.TestCase):
    def test_no_treatment_outside_b(self):
        for high,mode in product(g.HIGH,g.MODES):
            self.assertEqual(g.dispatch("L",high,mode),g.old.LOW_FIXED)
            self.assertEqual(g.dispatch("U",high,mode),g.HIGH[high])

    def test_alternatives(self):
        for high in g.HIGH:
            actions=[g.dispatch("B",high,m) for m in g.MODES]
            self.assertEqual(actions,[g.old.SIDE,g.RAW,g.HIGH[high],g.old.LOW_FIXED])
            self.assertEqual(g.dispatch("U",high,"absorb"),g.dispatch("B",high,"absorb"))
            self.assertEqual(g.dispatch("L",high,"low"),g.dispatch("B",high,"low"))

    def test_unsupported(self):
        for branch,high,mode in (("H","ub","plain"),("U","jr","low"),("U","ub","local2")):
            with self.assertRaises(ValueError):
                g.dispatch(branch,high,mode)

    def test_design(self):
        pairs,facts=design()
        self.assertEqual(len(set(g.ARMS)),5)
        self.assertEqual(len(set(g.SPECS.values())),8)
        self.assertEqual(len(set(d.comparisons())),6)
        self.assertTrue(all(a!=b for a,b in pairs))
        self.assertEqual(facts["side_absorb"],["r34_p_111","b6_p_bin","r35_j_local","m15_p_lf_j"])
        for h,m in product(g.HIGH,g.MODES[1:]):
            self.assertIn((g.name(h,m),g.name(h,"local")),pairs)

    def test_threshold_effect(self):
        a=Value(1.,3,b"12","pos","visual",1,1,"U","J",None,None)
        y=d.change(replace(a,branch="H"),a,1.,0.,True)
        self.assertEqual((y["lost"],y["lost_at_recalibration"],y["fixed_lost"]),(1,1,0))
        y=d.change(a,a,1.,0.,False)
        self.assertEqual((y["rescued"],y["rescued_at_recalibration"],y["fixed_rescued"]),(1,1,0))
        for k in ({"score":2.},{"selection":7},{"order":b"21"}):
            with self.assertRaises(ValueError):
                d.change(replace(a,**k),a,1.,0.,True)

    def test_cancellation(self):
        row=Value(0.,1,b"a","p","v",0,1,"B","side",None,None)
        new=replace(row,score=2.,selection=2,position="q",order=b"b",hit=1)
        y=d.change(new,row,2.,1.,True)
        self.assertEqual((y["rescued"],y["fixed_rescued"],y["threshold_canceled"]),(0,1,1))

    def test_different_order_only_allowed_for_same_lm_rows(self):
        keys=set(g.sw.INPUT+g.READOUT)
        src=dict.fromkeys(keys,None)
        original=dict(src,arm="base",readout_arm="base",score=1.,yes=2.,no=1.,
                      order=list(range(192)),selected=list(range(192)))
        test=dict(original,arm="cut",readout_arm="@R01/base",order=list(reversed(original["order"])))
        g.verify_response(test,{},{"base":original})
        test["position_hash"]="bad"
        with self.assertRaises(ValueError):
            g.verify_response(test,{},{"base":original})


if __name__=="__main__":unittest.main()
