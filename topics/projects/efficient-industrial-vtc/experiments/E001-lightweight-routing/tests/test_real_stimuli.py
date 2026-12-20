import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from ivt.spec import E1, PROMPT
sys.path.insert(0,str(E1.parent/"E003-real-iad-scorer"))
from real_eval.stimuli import Stimulus, Cohort, unique


class RealRequests(unittest.TestCase):
    def test_correct_template_and_ids(self):
        self.assertEqual(Stimulus("c-h","binary",PROMPT,"native/anon.jpg",repeat=1).limit,32)
        with self.assertRaises(AssertionError):
            Stimulus("r-h","binary",PROMPT,None)
        with self.assertRaises(AssertionError):
            Stimulus("r-h","binary",PROMPT,"native/a.jpg",repeat=2)
        with self.assertRaises(AssertionError):
            Stimulus("r-h","binary",PROMPT+"!","native/a.jpg")
        q = "Where?\nA. aa\nB. bb\nC. cc\nD. dd\nE. ee\nAnswer with one option letter only."
        self.assertEqual(Stimulus("r-h","location",q,None,"text-only").labels,tuple("ABCDE"))
        with self.assertRaises(AssertionError):
            Stimulus("r-h","location",q.replace("E.","F."),None,"text-only")

    def test_duplicate_id_and_lock(self):
        with self.assertRaises(ValueError):
            unique(["q","q"],str)
        with TemporaryDirectory() as d:
            (Path(d)/"summary.json").write_text("{}")
            with self.assertRaises(AssertionError):
                Cohort(Path(d))

    def test_quick_rest_and_shards(self):
        c = object.__new__(Cohort)
        c.keys = {"quick":[8,4],"design":list(range(12))}
        batches = [c.select("rest",i,3) for i in range(3)]
        self.assertEqual(sorted(sum(batches,[])+c.select("quick",0,1)),list(range(12)))
