"""Twin carrier geometry, direction and isolation checks on CPU."""
import unittest
import torch

from e002.inc_twin import build, choose, design, replay, response
from e002.inc_twin_check import factorial


class TwinTests(unittest.TestCase):
    def test_slot_assignment(self):
        raw = {"A":torch.arange(576)[:,None]}
        carriers = {"R":torch.full((100,1),-1), "C":torch.full((100,1),-2)}
        rc = build(raw,carriers,"RC","A")
        cr = build(raw,carriers,"CR","A")
        self.assertTrue(torch.equal(rc[:476],cr[:476]))
        self.assertTrue(torch.equal(rc[476:576],cr[576:676]))
        self.assertTrue(torch.equal(cr[476:576],carriers["C"]))
        with self.assertRaises(ValueError):
            build(raw,carriers,"CC","A")

    def test_isolation(self):
        normal = [torch.ones(200,3,dtype=torch.bfloat16) for _ in range(28)]
        donor = [torch.full((100,3),2.,dtype=torch.bfloat16) for _ in range(28)]
        expected = [0]*14 + [100]*7 + [0]*7
        for target, other in (("early","late"), ("late","early")):
            result = replay(normal,donor,target)
            rows = response(result,normal)
            self.assertEqual(rows[target]["count"],expected)
            self.assertEqual(rows[other]["count"],[0]*28)
            self.assertEqual(rows[target]["relative_norm"],1.)
            self.assertTrue(all(torch.equal(r,normal[0]) for r in normal))
        self.assertIs(replay(normal,None,"identity"),normal)
        with self.assertRaises(ValueError):
            replay(normal,donor[:-1],"early")

    def test_factorial(self):
        a = factorial(dict(RC_early=0.,RC_late=3.,CR_early=2.,CR_late=1.))
        self.assertEqual(a["C_minus_R"],2.)
        self.assertEqual(a["late_minus_early"],1.)

    def test_shards(self):
        d = list(design())
        self.assertEqual(len(set(d)),14)
        for k,v in (("binary","base"),("type","base"),("type","shift"),("location","base"),("location","shift")):
            self.assertTrue(choose("both",k,v))
            self.assertNotEqual(choose("base",k,v),choose("shift",k,v))
            self.assertTrue(choose(k,k,v))
