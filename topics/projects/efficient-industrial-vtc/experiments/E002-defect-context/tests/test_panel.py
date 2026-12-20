import sys
from pathlib import Path
import unittest

E = Path(__file__).resolve().parents[2]
for folder in ("E001-lightweight-routing","E003-real-iad-scorer"):
    sys.path.insert(0,str(E/folder))

from diagnostics.panel import replay_flags,replay_plan,strict


def record(s, raw="Yes.", ids=None):
    return dict(s=s,raw_response=raw,generated_ids=ids or [10,11],option_logits=[s,0.])


class Replay(unittest.TestCase):
    labels = ("Yes","No")

    def test_exact_threshold_and_zero_are_eligible(self):
        flags = replay_flags([record(.3),record(0.)],self.labels,.3,0.)
        self.assertEqual(flags,["alarm-boundary","option-tie","zero-boundary","zero-flip"])
        self.assertIsNone(strict(record(.1),self.labels))
        self.assertEqual(strict(record(.1,"  YES "),self.labels),"Yes")
        self.assertIsNone(strict(record(.1,"A."),("A","B")))

    def test_allow_nonbinary_ties_and_raw_output_changes(self):
        self.assertEqual(replay_flags([record(2.,"A."),record(2.,"B.",[1])],
                         ("A","B"),1.,9.),["output-change"])

    def test_union_preserves_distinct_controls(self):
        row = dict(reason=None,original_path_id="A",arms=[{"path_id":"B"},{"path_id":"C"}])
        plan = {"trace":[row,row,dict(reason="not-available")],"unique":dict.fromkeys(["full","A","B","C"]),
                "starts":[dict(selector="uniform",divisor=3,path_id="A")]}
        outputs = {"full":record(1),"A":record(1),"B":record(.5),"C":record(-.2)}
        outcome = replay_plan(plan,outputs,self.labels,-.6,.1)
        self.assertEqual(outcome["paths"],["A","B","C","full"])
        self.assertEqual(outcome["repeat"],3)
        self.assertEqual(outcome["reasons"],{"0":["zero-flip"],"1":["zero-flip"]})
        outputs["C"]=record(.6)
        self.assertEqual(replay_plan(plan,outputs,self.labels,-.6,.1)["paths"],[])
