"""R39 tamper tests independent of startup and source maps."""
import unittest
from copy import deepcopy
from medoid_verify import ARMS, EXPECTED, KEY, price, check


def fixture(low=False):
    desc=dict(price=price(32),bank_signature="bound",fits=dict(zip(EXPECTED[:2],("pk","no"))))
    group={}
    basis={}
    for i,a in enumerate(ARMS):
        gate=EXPECTED[min(i,1)]
        action="X_RO_2_FO" if low else "j12_joint" if i==2 else "X_OO_8_FO"
        evidence=dict.fromkeys(KEY,1)
        evidence.update(id="example",x=None,arm=EXPECTED[i],action=action,k=192,steps=192,
                        branch="L" if low else "H",signals={gate:0.4},maps_sha="four",
                        selected=[action],order=[action],score=3 if action=="j12_joint" else 0)
        basis[EXPECTED[i]]=evidence
        group[a]={**deepcopy(evidence),**desc["price"],"arm":a,"tracks":{action:192},"gate_arm":gate,
                  "residual_used":low,"local_used":False,"dual":False,"fit_sha":desc["fits"][gate],
                  "bank_signature":"bound","merger_sha":"m","gram_sha":"g"}
    basis["c18_p_j"]=dict(group[ARMS[2]],maps_sha="original",arm="c18_p_j")
    return group,basis,desc


class Integrity(unittest.TestCase):
    def test_price(self):
        for n in (12,32):
            p=price(n)
            self.assertEqual(p["middle_bytes"]*4+p["merger_bytes"],n*21823488)
            self.assertEqual(p["pair_count"],n*3981312)
            self.assertEqual(p["resident_bytes"],p["bank_bytes"]+80)
        with self.assertRaises(AssertionError):
            price(8)

    def test_exact(self):
        for low in (True,False):
            group,basis,desc=fixture(low)
            self.assertEqual(set(check(group,basis,desc)),set(ARMS))

    def test_drift(self):
        for path in ("maps_sha","merger_sha","gram_sha","fit_sha","bank_signature","gate_arm",
                     "middle_rows","bank_bytes","resident_bytes","pair_count","signals","order",
                     "selected","position_hash","score","branch","action","dual","tracks","k"):
            with self.subTest(path=path):
                group,basis,desc=fixture()
                group[ARMS[2]][path]="changed"
                with self.assertRaises(AssertionError):
                    check(group,basis,desc)

    def test_head_identity(self):
        group,basis,desc=fixture(True)
        del basis["c18_p_j"]["gram_sha"]
        with self.assertRaises(KeyError):
            check(group,basis,desc)
