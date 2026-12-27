import unittest

from retakeupdate.withdraw_score import classify,movement


class Withdrawal(unittest.TestCase):
    def test_tracks(self):
        self.assertTrue(classify("123","153",1,"2","5")["tracks"])
        self.assertFalse(classify("123","183",1,"2","5")["tracks"])
        self.assertTrue(classify("123","124",1,"2","5")["others_only"])
        self.assertFalse(classify("153","153",1,"2","5")["to_b"])

    def test_signal(self):
        before=[0]*11
        after=[0]*11
        before[5],after[2]=2,1
        self.assertEqual(movement(before,after,"5","2"),3)
        self.assertEqual(movement(before,after,"2","5"),-3)
        self.assertEqual(movement(before,before,"2","5"),0)
