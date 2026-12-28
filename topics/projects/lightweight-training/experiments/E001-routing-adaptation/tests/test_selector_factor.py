import unittest
import numpy as np
from lt.selector_factor import comparisons, vs


class Interaction(unittest.TestCase):
    def setUp(self):
        self.keys=[(t,r) for t in ("m512","none",*vs.TRAIN[16]) for r in vs.ROUTES[16]]

    def test_signed_and_matched(self):
        x=np.zeros(len(self.keys))
        for a,b in (("selector",(7,8)),("wide",(12,24))):
            for route,z in zip(("selector","wide"),b):
                x[self.keys.index((a,route))]=z
        d={name:(right-left)@x for a,b,name,left,right in comparisons(16,self.keys)
           if a=="selector" and b=="wide"}
        self.assertEqual(d["own"],-17)
        self.assertEqual(d["match"],11)
        self.assertEqual(d["train_deploy_a"],-5)
        self.assertEqual(d["train_deploy_b"],-16)

    def test_same_answer_cancels(self):
        for k in (16,64):
            keys=[(t,r) for t in ("m512","none",*vs.TRAIN[k]) for r in vs.ROUTES[k]]
            choices=list(comparisons(k,keys))
            self.assertEqual(len(choices),60)
            for _,_,_,old,new in choices:
                self.assertEqual(old.sum(),new.sum())

    def test_weight_interaction_not_overall_change(self):
        rng=np.random.default_rng(42)
        routes={r:rng.uniform() for r in vs.ROUTES[16]}
        arms={t:rng.uniform() for t,_ in self.keys}
        z=np.array([arms[t]+routes[r] for t,r in self.keys])
        for a,b,name,old,new in comparisons(16,self.keys):
            if name=="match":
                self.assertAlmostEqual((new-old)@z,0.)

