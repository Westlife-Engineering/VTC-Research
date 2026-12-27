"""Counterfactual visibility, answer decoding and unsupported-correct bookkeeping."""
from itertools import product
import unittest

from retake.panel import state,possible,decisions
from retake.partial_score import censored,certificate,truth,methods,decoded
from retake.score import parse,simulate


class TestRetake(unittest.TestCase):
    @staticmethod
    def z(s):
        return dict(stop="eos",raw=s)

    def test_truth_over_every_digit(self):
        for x,y,j,k in product(["345","306"],["345","306","145"],[0,1],range(3)):
            opts = possible([x,y],j,k)
            self.assertEqual(len({tuple(u) for u in opts}),10)
            target = decisions(opts)
            self.assertEqual(target[("left","right")[j]],"R")
            g = dict(codes=[x,y],target=target,mode="key",side=j,digit=k)
            _,w = truth(g)
            self.assertEqual(w[j][k],"?")
            self.assertEqual(certificate(w),target["compare"])
        self.assertEqual(state(2,"other_right"),("other",1,0))
        self.assertEqual(state(1,"near_left"),("near",0,1))
        self.assertEqual(decisions([["341","341"]])["compare"],"Same")

    def test_missing_but_decidable(self):
        self.assertEqual(certificate(["?45","365"]),"Different")
        self.assertEqual(certificate(["?45","?45"]),"R")
        self.assertEqual(certificate(["345","345"]),"Same")
        self.assertEqual(censored("709",2),"7?9")
        self.assertEqual(censored("709",0),"709")
        self.assertEqual(certificate(["345",""]),"")
        self.assertEqual(parse("occlusion",self.z("A.")),"")
        self.assertEqual(parse("occlusion",self.z("A."),True),"A")
        self.assertEqual(parse("left",self.z("R.."),True),"")
        self.assertEqual(decoded("joint",self.z("127 3?1")),"127 3?1")
        self.assertEqual(decoded("left",self.z("127?")),"")

    def test_methods(self):
        g = dict(codes=["345","365"],mode="other",side=0,digit=0,target={"left":"R","right":"365","compare":"Different"})
        old = dict(left="R",right="365",compare="R",force_left="945",force_right="365")
        new = dict(left="?45",right="365",joint="?45 365",missing_left="1",missing_right="0")
        a,b = methods(g,{k:self.z(v) for k,v in old.items()},{k:self.z(v) for k,v in new.items()})
        self.assertTrue(b["slot_both"])
        self.assertEqual(a["slot"]["known_ok"],5)
        self.assertTrue(a["slot"]["joint"] and a["known_slot"]["joint"] and a["joint"]["exact"])
        self.assertFalse(a["abstain"]["joint"] or a["blind_copy"]["exact"])
        p = [dict(force_ok=True,need=True),dict(force_ok=False,need=False)]
        q = [dict(force_ok=True),dict(force_ok=True)]
        r = {z["policy"]:z for z in simulate(p,q)}
        self.assertEqual(r["never"]["supported"],0)
        self.assertEqual(r["always"]["supported"],2)
        self.assertEqual(r["need"]["supported"],1)
