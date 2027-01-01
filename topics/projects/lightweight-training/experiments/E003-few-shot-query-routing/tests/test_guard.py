import unittest
import gpu_guard as g

class ExistingGuardTest(unittest.TestCase):
    def test_per_card_short_exit_streak(self):
        bad='2027-01-01 04:35:48 END gpu5 f36 rc=143 after 19 s\n'
        ok='2027-01-01 04:35:48 END gpu5 f64 rc=143 after 120 s\n'
        success='2027-01-01 04:35:48 END gpu5 f64 rc=0 after 7 s\n'
        self.assertEqual(g.short_exits([bad]*4,5),4)
        self.assertEqual(g.short_exits([bad]*4,4),0)
        self.assertEqual(g.short_exits([bad,bad,ok,bad],5),1)
        self.assertEqual(g.short_exits([bad,success],5),0)
        self.assertEqual(g.short_exits([bad,'x WORKER gpu5 started'],5),0)
