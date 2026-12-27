"""A parent progress and the precommitted B primary claim. Synthetic flags only."""
import unittest
from qualification import parent_progress,PROGRESS


def make(*passed):
    return {"progress":[dict(role="parent",metric=k,point_pass=k in passed) for k in PROGRESS]}


class Progress(unittest.TestCase):
    def test_locked_order(self):
        self.assertEqual(parent_progress("TA03","structure",make("tiny","structure")),"structure")
        self.assertEqual(parent_progress("TA03","p50",make("p50","tiny","fpr")),"p50")
        self.assertEqual(parent_progress("TA03","structure",make("tiny","p50","fpr")),"tiny")
        self.assertEqual(parent_progress("TA03","p50",make("fpr","structure")),"fpr")
        self.assertEqual(parent_progress("TA03","p50",make("structure")),"structure")
        self.assertEqual(parent_progress("TA03","p50",make()),"p50")
        self.assertEqual(parent_progress("TA05","p50",make("tiny")),"p50")

    def test_incomplete_fails(self):
        cases=make("tiny")
        cases["progress"][-1]["point_pass"]=None
        with self.assertRaises(AssertionError):
            parent_progress("TA03","structure",cases)
        with self.assertRaises(AssertionError):
            parent_progress("TA03","p50",{"progress":[]})
