"""Synthetic V7c checks. No task assets or host model required."""
import unittest

import torch

from lt import exchange_amplitude as v7c
from lt.evidence import Comparison
from lt.host import Adapter


class AmplitudeTest(unittest.TestCase):
    def test_normalize(self):
        x = torch.zeros(4,1280)
        x[:,0],x[:,1] = 3.,4.
        for lanes in (32,128):
            self.assertTrue(torch.equal(v7c.normalize_peak(x,lanes),x/5))
        with self.assertRaisesRegex(ValueError,"peak shape"):
            v7c.normalize_peak(x[:3],32)

    def test_replay_and_gate(self):
        model = Comparison(Adapter("m512"),"v_peak").eval()
        with torch.no_grad():
            model.up.bias.fill_(1.)
            model.content_up.weight.fill_(.25)
            model.content_down.bias.fill_(1.)
        extra = torch.zeros(64,1289)
        extra[::16,8] = 1
        base,m,c,y = v7c.project(model,torch.ones(64,3584,dtype=torch.bfloat16),extra)
        self.assertTrue(torch.equal(base,m))
        self.assertTrue(torch.equal(c.any(dim=1),extra[:,8].bool()))
        self.assertTrue(torch.equal(y,(base+(m+c)).bfloat16()))

    def test_angle_and_scale(self):
        b = torch.ones(64,2)
        m = torch.tensor([1.,0.]).repeat(64,1)
        c = torch.zeros_like(m)
        scaled = v7c.measures(b,2*m,c,m,c)
        self.assertAlmostEqual(scaled["change_parallel"],1.,places=5)
        self.assertAlmostEqual(scaled["change_orthogonal"],0.,places=5)
        rotated = v7c.measures(b,m.flip(1),c,m,c)
        self.assertAlmostEqual(rotated["change_parallel"],-1.,places=5)
        self.assertAlmostEqual(rotated["change_orthogonal"],1.,places=5)
        self.assertEqual(rotated["m_ee_cos"],0.)

    def test_product_pairing(self):
        def row(bad,prod,x,dev="dev1",state="visible"):
            return dict(ee_invalid=bad,category=prod,dev=dev,state=state,x=x)
        block = [row(1,"p",2),row(0,"p",2),row(0,"q",1),row(0,"p",1,"dev2"),
                 row(0,"p",1,state="normal")]
        n,raw,matched = v7c.rank_pairs(block,["x"])
        self.assertEqual(n["matched_pairs"],1)
        self.assertEqual(matched[0],.5)
        self.assertEqual(raw[0],.875)
        with self.assertRaisesRegex(ValueError,"empty product"):
            v7c.rank_pairs([block[0],block[-1]],["x"])

    def test_shared_shift_energy(self):
        x = torch.tensor([0.,3.])
        self.assertEqual(v7c.shared_energy([(x,9.),(x,9.)]),dict(shared=1.,per_image=1.))
        self.assertEqual(v7c.shared_energy([(x,9.),(-x,9.)]),dict(shared=0.,per_image=1.))
        self.assertEqual(v7c.shared_energy([(x,18.)]),dict(shared=.5,per_image=.5))
