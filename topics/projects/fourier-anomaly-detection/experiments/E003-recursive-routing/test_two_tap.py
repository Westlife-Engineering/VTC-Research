"""R52. Validate the exact no-16 field, on-demand CP and four independent route witnesses."""
from copy import deepcopy
import unittest
import numpy as np
import gate_replay as g
import two_tap_router as live
from two_tap_verify import check,cost,VISUAL,EVIDENCE,PARENT
from two_tap_router import TRIPLE,BINARY,ARMS,LF,B,J,UB


def fixture(b):
    signals=dict(PKB0131=2.0 if b!="L" else 1.0)
    if b!="L":signals.update(CP31=.8 if b=="U" else .1)
    sample=dict.fromkeys((*VISUAL,*EVIDENCE),1)
    sample.update(id="q",k=192,text_rows=37,n=576,x=None,steps=192,maps_sha="test",
                  merger_sha="m"*64,gram_sha="g"*64)
    basis={PARENT:dict(sample,arm=PARENT,action=J)}
    group={}
    for i,a in enumerate(ARMS):
        region=b if a in TRIPLE or b=="L" else "H"
        action=LF if b=="L" else B if region=="B" else J if i%2 else UB
        ref=dict(sample,arm=a,branch=region,action=action,signals=dict(PKB0131=signals["PKB0131"]))
        if a in TRIPLE:ref.update(cp_pass=None if b=="L" else b=="U")
        basis[a]=ref
        group[a]=dict(deepcopy(ref),fit_sha="fit",active_taps=[8,24],dual=False,local_used=region=="B",
                      residual_used=b=="L",tracks={action:192},anomaly_sha=("x" if region=="B" else "m")*64,
                      **cost(12,a,region))
        if a in TRIPLE:group[a]["signals"]=dict(signals)
    return group,basis,{"n":12,"fit_sha":"fit"},b,signals,"test"


class Checks(unittest.TestCase):
    def test_order(self):
        for i,a in enumerate(ARMS):
            taps,fields=live.needs(a)
            self.assertEqual(taps,(8,24))
            self.assertEqual(fields,("merger","layer8","layer24")+(("window3",) if i<2 else ()))
            for n in (12,32):
                for region in (("L","U","B") if i<2 else ("L","H")):
                    p=cost(n,a,region)
                    self.assertEqual(p["bank_bytes"],n*(576*3584*2+2*2304*1280*2)+4608*(region=="B"))
                    self.assertEqual(p["resident_bytes"],n*(576*3584*2+2*2304*1280*2)+4608*(i<2)+64)

    def test_synthetic_gate(self):
        rng=np.random.default_rng(81)
        normal=rng.random((32,4,576),dtype=np.float32)
        normal[:,2]*=1.e-6
        fit=live.fitted(normal)
        old=g.stats(normal,(0,1,3))
        self.assertEqual(set(fit),{"layers","PKB0131"})
        for name,z in fit.items():
            for x,y in zip(z,old[name],strict=True):
                np.testing.assert_array_equal(x,y)
        observed=set()
        for i in range(64):
            maps=rng.random((4,576),dtype=np.float32)
            if i==0:maps[:]=np.float32(1.9)
            if i==1:
                maps[:]=np.float32(.3)
                maps[:,17:55]=np.float32(1.9)
            if i==2:maps[:]=np.float32(.2)
            b,_,s=g.classify(maps,old,(0,1,3),False)
            observed.add(b)
            for j,arm in enumerate(ARMS):
                region,action,signals=live.classify(arm,maps[[0,1,3]],fit,192)
                self.assertEqual(region,b if b=="L" or arm in TRIPLE else "H")
                expected=LF if b=="L" else B if region=="B" else J if j%2 else UB
                self.assertEqual(action,expected)
                self.assertEqual(signals,{k:v for k,v in s.items() if k=="PKB0131" or (k=="CP31" and j<2)})
                maps[2]=rng.random(576,dtype=np.float32)
                self.assertEqual(live.classify(arm,maps[[0,1,3]],fit,192),(region,action,signals))
        self.assertEqual(observed,{"L","U","B"})

    def test_matched(self):
        for b in "LUB":
            totals=check(*fixture(b))
            self.assertEqual(len(totals),4)
            self.assertEqual(sum(x["window"] for x in totals.values()),(b=="B")*9216)

    def test_tamper(self):
        for b in "LUB":
            for key in ("active_taps","fit_sha","signals","window_bytes","middle_bytes","order",
                        "position_hash","score","action","maps_sha","residual_used","local_used","steps"):
                data=fixture(b)
                data[0][TRIPLE[1]][key]="changed"
                with self.assertRaises(AssertionError):check(*data)

    def test_reject_wrong_kind(self):
        with self.assertRaises(ValueError):
            live.fitted(np.zeros((12,3,576),np.float32))
        for a in ARMS:
            with self.assertRaises(ValueError):
                live.classify(a,np.zeros((4,576),np.float32),{},192)
        with self.assertRaises(KeyError):live.needs("full")


if __name__=="__main__":unittest.main()
