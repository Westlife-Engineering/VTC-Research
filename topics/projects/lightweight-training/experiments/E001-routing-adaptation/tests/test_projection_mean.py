"""Synthetic train-only mean and loader contract checks."""
import math
import unittest
from unittest.mock import patch

import torch

from lt import projection_mean as pm


class ProjectionMeanTest(unittest.TestCase):
    def test_projection_uses_both_biases(self):
        w = {"down.weight":torch.zeros(1,8),"down.bias":torch.ones(1),
             "up.weight":torch.ones(3584,1),"up.bias":torch.full((3584,),2.)}
        x = torch.zeros(64,8)
        target = torch.nn.functional.gelu(torch.ones(64,3584))+2
        torch.testing.assert_close(pm.project(x,w),target)

    def test_token_weighting_and_global_energy(self):
        x = torch.ones(64,3584)
        y = torch.full_like(x,3.)
        y[:32] = -1
        d,t,s,n = pm.moments([(x,2*x),(2*x,y)])
        self.assertEqual(n,128)
        self.assertTrue(torch.equal(t,1.5*x[0]) and torch.equal(d,torch.zeros_like(x[0])))
        self.assertAlmostEqual(s,math.sqrt(9/5))
        self.assertIsInstance(s,float)

    def test_signed_delta(self):
        x = torch.full((64,3584),2.)
        d,t,s,_ = pm.moments([(x,-x)])
        self.assertTrue(torch.equal(d,-2*x[0]) and torch.equal(t,-x[0]))
        self.assertEqual(s,1.)

    def test_reject_shape_zero_and_nonfinite(self):
        x = torch.ones(64,3584)
        for a in (x[:63],x*0,x*math.inf,x*math.nan):
            with self.assertRaises(ValueError):
                pm.moments([(a,x)])

    def test_reject_receipt_and_source_drift(self):
        with patch.object(pm,"digest",return_value="bad"):
            with self.assertRaisesRegex(ValueError,"summary"):
                pm.load_target()
            with self.assertRaisesRegex(ValueError,"source changed"):
                pm.verify_sources()
