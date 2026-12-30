"""Dose-matched J9 controls and transfer of the two endpoint thresholds."""
import unittest
from e002.inc_bank_policy import ARMS, POLICY, design


class BankPolicyTest(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(len(set(ARMS)),24)
        self.assertEqual(sum(k=="cc" for k in POLICY.values()),19)
        for arm in ARMS:
            self.assertEqual(POLICY[arm], "c0" if arm[1]=="0" else "cc")

    def test_factor_signs(self):
        bank = {a:int(a[1]=="c") for a in ARMS}
        pool = {a:int(a[0]=="c") for a in ARMS}
        effects = design()
        def estimate(k,z):
            return sum(c*z[a] for a,c in effects[k].items())
        for scores,b,p in [(bank,1,0),(pool,0,1)]:
            self.assertEqual(estimate("cd.bank",scores),b)
            self.assertEqual(estimate("cd.pool",scores),p)
            self.assertEqual(estimate("cd.interaction",scores),0)
            self.assertEqual(estimate("cd.advantage",scores),b)
        diagonal = {a:int(a[0]==a[1]) for a in ARMS}
        self.assertEqual(estimate("cd.bank",diagonal),0)
        self.assertEqual(estimate("cd.interaction",diagonal),2)
        self.assertEqual(estimate("cd-ef.interaction",diagonal),0)
