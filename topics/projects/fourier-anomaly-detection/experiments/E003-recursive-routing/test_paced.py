"""Validate coverage including resolutions picked only by one of the original two anchors."""
from itertools import product
from unittest import TestCase
import stage_paced as t
from stage_timing import ANCHORS
from paired import design

class Paced(TestCase):
    def test_each_reference(self):
        for ag,m,v in product(t.SIZES, repeat=3):
            trials={a:{"chosen":v} for a in t.ALL}
            trials["ag"]["chosen"]=ag
            trials[t.M]["chosen"]=m
            arms,pairs,facts=t.design(trials)
            self.assertEqual(set(arms),set(ANCHORS+t.TARGETS)|{ag,m,v})
            self.assertEqual(len(set(pairs)),len(pairs))
            self.assertTrue(all(a!=b and a in arms and b in arms for a,b in pairs))
            self.assertTrue(all((a,trials[a]["chosen"]) in pairs for a in t.ALL))
            refs,tags=t.sources(arms)
            self.assertEqual("V02" in tags,"resize532" in arms)
            self.assertEqual("V00" in tags,"resize616" in arms)
            self.assertEqual(set(arms),set(refs))
            design(dict(arms=arms,pairs=[list(pair) for pair in pairs],factorials=facts,
                        budgets={a:0 if a in t.SIZES else 192 for a in arms},timed_arms=arms))

    def test_exclusions(self):
        refs={a:{"chosen":t.FULL} for a in t.ALL}
        with self.assertRaises(AssertionError):t.design({a:refs[a] for a in t.TARGETS})
        with self.assertRaises(AssertionError):t.design(dict(refs,ag={"chosen":"resize672"}))

    def test_opposite_targets(self):
        refs={a:{"chosen":t.FULL} for a in t.ALL}
        refs[t.TARGETS[0]]={"chosen":"resize532"}
        refs["ag"]={"chosen":"resize616"}
        arms,pairs,_=t.design(refs)
        self.assertEqual(len(arms),21)
        for a in t.ALL:
            self.assertTrue(all((a,b) in pairs for b in t.SIZES))
