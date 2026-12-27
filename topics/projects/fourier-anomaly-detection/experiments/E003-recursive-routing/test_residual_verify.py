"""R46. Detect independent path, residual and pure distance defects."""
from copy import deepcopy
import unittest
import numpy as np
from arm_checks import VISUAL,EVIDENCE
from farthest import witness
from residual_track import ALL,ARMS,PARENT,LOW,settings,select
from residual_track_verify import check,GATE,INTEGER


def example(low):
    row=dict.fromkeys((*VISUAL,*EVIDENCE,*GATE),1)
    row.update(id="toy",branch="L" if low else "H",action=LOW if low else "j12_joint",k=192,
               order=list(range(192)),selected=list(range(192)),steps=192,x=None)
    group={}
    for a in ALL:
        spec=settings(a,row["branch"])
        group[a]=dict(deepcopy(row),arm=a,parent_arm=PARENT,**spec,dual=False,local_used=False,
                      tracks={row["action"]:192},residual_sha="9"*64 if spec["residual_used"] else None)
        if a in INTEGER and low:
            group[a]["step_ties"]=192
    return group,dict(row,arm=PARENT),dict(row,arm="r27_zero")


class Verify(unittest.TestCase):
    def test_directional(self):
        x=np.random.default_rng(45).uniform(-1,1,(576,576)).astype(np.float32)
        z=np.zeros(576,dtype=np.float32)
        o,_=select("r46_plain_only",x,z)
        self.assertIn(witness(x,o),range(193))
        with self.assertRaises(AssertionError):
            witness(x,o[::-1])
        self.assertEqual(witness(np.eye(576,dtype=np.float32),np.arange(192)),192)

    def test_forks(self):
        self.assertIsNone(check(*example(False))[1])
        self.assertEqual(check(*example(True))[1],0)

    def test_mismatch(self):
        for k in ("tracks","signals","weight","schedule","residual_sha","residual_distance",
                  "coverage_mode","local_used","gram_sha","x","score","yes","position_hash"):
            with self.subTest(k=k):
                group,ref,zero=example(True)
                group[ARMS[0]][k]="tamper"
                with self.assertRaises(AssertionError):
                    check(group,ref,zero)
