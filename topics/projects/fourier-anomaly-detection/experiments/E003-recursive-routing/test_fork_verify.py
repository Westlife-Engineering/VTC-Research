"""Exercise three independent witness streams, including the alpha=4 raw B control."""
from copy import deepcopy
import unittest
from fork_verify import ARMS,ACTIONS,LOCAL,P,PARENT,VISUAL,EVIDENCE,price,check


def fixture(branch):
    signals={"PKB0131":1.0}
    if branch!="L":
        signals.update(CP31=0.8)
    sample=dict.fromkeys((*EVIDENCE,*VISUAL),1)
    sample.update(id="test",k=192,text_rows=37,n=576,branch=branch,signals=signals,gram_sha="g",
                  x=None,steps=192,maps_sha="map",merger_sha="m"*64)
    parent=dict(sample,arm=P,action=LOCAL if branch=="B" else "p61",signals=dict(signals))
    if branch=="L":
        parent["signals"]["MS0297"]=1.1
    basis={P:parent,PARENT:dict(sample,arm=PARENT,action="j12_joint")}
    group={}
    for a,op in zip(ARMS,ACTIONS[branch],strict=True):
        truth=dict(sample,arm=a,action=op)
        basis[a]=truth
        group[a]=dict(deepcopy(truth),gate_arm="b6_p_l",selector_action=LOCAL if op=="plain_4" else op,
                      anomaly_sha="a"*64 if op==LOCAL else "m"*64,tracks={op:192},residual_used=branch=="L",
                      local_used=op==LOCAL,dual=False,**price(12,a,branch))
    return group,basis,{"n":12}


class Checks(unittest.TestCase):
    def test_payload(self):
        for n in (12,32):
            for i,a in enumerate(ARMS):
                for b in ACTIONS:
                    p=price(n,a,b)
                    self.assertEqual(p["resident_bytes"],n*21823488+80+(i<2)*4608)
                    self.assertEqual(p["bank_bytes"],n*21823488+(i<2 and b=="B")*4608)

    def test_match(self):
        for b in ACTIONS:
            counts=check(*fixture(b))
            self.assertEqual(sum(t["window"] for t in counts.values()),9216 if b=="B" else 0)

    def test_mismatch(self):
        for b in ACTIONS:
            for field in ("gate_arm","maps_sha","residual_used","local_used","selector_action",
                          "signals","anomaly_sha","tracks","window_resident_bytes","window_bytes",
                          "branch","position_hash","order","yes","score","merger_bytes"):
                with self.subTest(branch=b,field=field):
                    group,basis,desc=fixture(b)
                    group[ARMS[1]][field]="bad"
                    with self.assertRaises(AssertionError):
                        check(group,basis,desc)
