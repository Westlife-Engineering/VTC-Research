"""Counterexamples for map assignment, union areas, repeated inputs and de-meaning."""
import itertools
import unittest

import numpy as np
import torch

from semanticbudget.groups import allocation,counts,LEVELS,spans
from semanticbudget.joint import pool
from semanticbudget.layout import ALL,TRIALS,plan
from semanticbudget.score import overlap
from semanticbudget.shuffle import shuffled
from semanticbudget.language_score import association


class SemanticBudget(unittest.TestCase):
    def test_disjoint_utility(self):
        a = np.arange(36,dtype=float)
        z = allocation(a,a)
        self.assertEqual(z.tolist(),[0]*16+[1]*16+[2]*4)
        self.assertEqual(counts(z),144)
        self.assertEqual(sorted(np.concatenate(spans(z)).tolist()),list(range(576)))
        x = torch.arange(576).reshape(-1,1).float()
        u = pool(x,z)
        self.assertEqual(float(u[0,0]),(0+3*24+3)/2)
        self.assertEqual(float(u[-1,0]),575.)

    def test_union(self):
        b = dict(width=18,height=18,gt_boxes=[[0,0,6,3],[3,0,9,3],[4,0,5,3]])
        u = overlap(b)
        np.testing.assert_allclose(u,np.r_[np.ones(3)/3,np.zeros(33)])

    def test_derangement(self):
        a = np.eye(6)
        y,other,means = shuffled(a)
        self.assertTrue(np.all(y==1) and np.all(other==0))
        self.assertEqual(len(means),265)
        self.assertTrue(np.all(means==0))
        rng = np.random.default_rng(44)
        u = rng.uniform(size=(6,6))
        self.assertAlmostEqual(shuffled(u)[2].mean(),u[~np.eye(6,dtype=bool)].mean())

    def test_policy_has_no_preferred_sign(self):
        gen = np.random.default_rng(2026)
        z = gen.normal(size=(len(TRIALS),3,8))
        visual = gen.uniform(size=len(TRIALS))
        s = gen.uniform(size=(2,36))
        a = plan(z,visual,s,2,19)
        b = plan(-z,visual,s,2,19)
        self.assertTrue(np.array_equal(a,b))
        self.assertTrue(np.all(np.sort(a[3:],axis=1)==LEVELS))
        self.assertTrue(np.array_equal(a[ALL.index("semantic")],a[ALL.index("book2")]))

    def test_within_photo(self):
        a = np.array([[1.,2.,3.],[11.,12.,13.]])
        b = -a+np.array([[100.],[200.]])
        self.assertGreater(np.corrcoef(a.ravel(),b.ravel())[0,1],0)
        self.assertAlmostEqual(association(a,b),-1.)
        self.assertEqual(association(a,b*0),"")
