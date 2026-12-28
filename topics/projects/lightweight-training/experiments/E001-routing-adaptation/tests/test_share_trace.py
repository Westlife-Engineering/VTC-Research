import copy
import unittest
from lt.share_trace import ARMS, EXTRA, audit_branches, control
import os


def fixture():
    records=[]
    for arm in ARMS+EXTRA:
        v=0.25 if arm[1]=="D" else 0.1
        share=dict(sha256=("ba" if arm[1]=="D" else "ac")*32,
                   by_field_layer=[[[v, v*.6, 0., .9] for _ in range(28)] for _ in range(4)])
        records.append(dict(lengths=[132,158,154,162],end=116,arm=arm,native=copy.deepcopy(share),
                    actual=share,logits=arm[0]*64,mass_error=1e-7,sum_error=3e-7))
    return records


class Audit(unittest.TestCase):
    def test_donor(self):
        records=fixture()
        audit_branches(records,ARMS+EXTRA)
        records[3]["actual"]["sha256"]="00"*32
        with self.assertRaisesRegex(ValueError,"donor"):
            audit_branches(records,ARMS+EXTRA)

    def test_replay(self):
        records=fixture()
        records[-1]["logits"]="a"*64
        with self.assertRaisesRegex(ValueError,"self replay"):
            audit_branches(records,ARMS+EXTRA)
        records=fixture()
        records[-1]["sum_error"]=.01
        with self.assertRaisesRegex(ValueError,"roundoff"):
            audit_branches(records,ARMS+EXTRA)

    @unittest.skipUnless(os.getenv("K3_TRACE_K1"),"registered K1 endpoints")
    def test_parents(self):
        for w in ("wide","full"):
            for r in ("wide","div"):
                self.assertEqual(len(control(w,r)),3072)
