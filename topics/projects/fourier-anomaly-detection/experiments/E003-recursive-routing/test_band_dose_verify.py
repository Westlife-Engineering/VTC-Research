"""Independent extent, trace integrity and unchanged H route."""
from copy import deepcopy
from hashlib import sha256
import unittest
import numpy as np
from arm_checks import EVIDENCE,VISUAL
from band_dose import PARENT,ALL,BOTH,TOP,BOTTOM,select
from band_dose_verify import KEYS,verify


def case(high=False,tied=False):
    a=np.arange(576,dtype=np.float32)/576
    order=list(range(0,576,3)) if not tied else list(range(192))
    base=dict.fromkeys((*KEYS,*EVIDENCE,*VISUAL),1)
    base.update(arm=PARENT,order=order,selected=order,id="s",visual_hash="b"*64,
                merger_sha=sha256(a.tobytes()).hexdigest(),branch="H" if high else "L")
    group={}
    for arm in ALL:
        o,t=select(order,a,base["visual_hash"],base["branch"],arm)
        group[arm]=dict(deepcopy(base),arm=arm,order=o.tolist(),selected=sorted(o.tolist()),parent_arm=PARENT,**t)
    return group,base,a


class Checks(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(verify(*case()),96)
        self.assertEqual(verify(*case(high=True)),0)
        self.assertEqual(verify(*case(tied=True)),0)

    def test_tamper(self):
        for arm,k in ((TOP,"m"),(TOP,"pair_sha"),(BOTH,"parent_order_sha"),(BOTTOM,"swaps"),
                      (BOTTOM,"delta_a_bottom"),(BOTH,"gram_sha"),(BOTH,"capacity_top")):
            with self.subTest(key=k):
                g,r,a=case()
                g[arm][k]=777
                with self.assertRaises(AssertionError):verify(g,r,a)

    def test_exchange_sides(self):
        g,r,a=case()
        g[TOP]["order"]=g[BOTTOM]["order"]
        with self.assertRaises(AssertionError):verify(g,r,a)
