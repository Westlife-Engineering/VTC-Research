from copy import deepcopy
import unittest
from arm_checks import VISUAL,EVIDENCE
from frozen_route import ARMS,ALL,CHECK,SPECS,PARENT,OFF,LOW
from frozen_verify import GATE,LABELS,check,contrast
from stage_frozen_lf import design


def fixture(low):
    common=dict.fromkeys((*VISUAL,*EVIDENCE,*GATE),1)
    action=LOW if low else "j12_joint"
    common.update(k=192,x=None,steps=192,order=list(range(192)),selected=list(range(192)),id="example",
                  branch="L" if low else "H",action=action)
    sig="91"*32 if low else None
    base=dict(deepcopy(common),arm=PARENT)
    off=dict(deepcopy(common),arm=OFF,residual_sha=sig)
    group={a:dict(deepcopy(common),arm=a,residual_used=low,residual_sha=sig,
                  parent_arm=PARENT,tracks={action:192},dual=False,local_used=False,
                  intervention=dict(SPECS[a]) if low else None) for a in ALL}
    return group,base,off


class Check(unittest.TestCase):
    def test_design(self):
        pairs,local,facts=design()
        self.assertEqual(len(set(pairs)),61)
        self.assertEqual(len(set(local)),19)
        self.assertEqual(len(facts),6)
        for j,a in enumerate(ALL):
            self.assertEqual(SPECS[a],dict(freeze_base=bool(j&4),freeze_rank=bool(j&2),cover=not bool(j&1)))
        for members in facts.values():
            a,b,c,d=[LABELS.index(x) for x in members]
            self.assertTrue((a^b)==(c^d) and (a^c)==(b^d))
            self.assertIn((a^b),(1,2,4))
            self.assertIn((a^c),(1,2,4))

    def test_stages(self):
        for low in (True,False):
            group,base,off=fixture(low)
            for arm in (ALL,ARMS):
                self.assertEqual(len(check({a:group[a] for a in arm},base,off)),16*low)

    def test_control(self):
        group,b,o=fixture(True)
        group[CHECK[0]]["order"][2:4]=[3,2]
        with self.assertRaises(AssertionError):check(group,b,o)
        group,b,o=fixture(False)
        group[ARMS[0]]["order"][2:4]=[3,2]
        with self.assertRaises(AssertionError):check(group,b,o)
        group,b,o=fixture(True)
        group[ARMS[-1]]["intervention"]["cover"]=True
        with self.assertRaises(AssertionError):check(group,b,o)

    def test_prefix(self):
        group,b,o=fixture(True)
        row=group[ARMS[1]]
        row["order"][1:3]=[2,1]
        with self.assertRaises(AssertionError):check(group,b,o)
        group,b,o=fixture(True)
        row=group[ARMS[1]]
        row["order"][2:4]=[3,2]
        got=check(group,b,o)[OFF,ARMS[1]]
        self.assertEqual((got["first"],got["displaced"]),(3,0))

    def test_displacement(self):
        group,b,o=fixture(True)
        row=group[ARMS[0]]
        row["order"][-1]=row["selected"][-1]=192
        row["score"]=2
        res=check(group,b,o)[PARENT,ARMS[0]]
        self.assertEqual(res,dict(first=192,displaced=1,set_changed=1,order_changed=1,score_changed=1,delta=1))
