"""Synthetic tests of layer coincidence and strict support maxima."""
from collections import Counter,defaultdict
import unittest
import numpy as np
import joint_exceedance as je


def arm_inputs():
    group={}
    for j,a in enumerate((je.bi.LOW,je.bi.HIGH)):
        r={k:j for k in je.bi.SOURCE}
        r.update(steps=192,arm=a,action=a)
        group[a]=r
    low=dict(group[je.bi.LOW],branch="L",maps_sha="test")
    return group,low


class Thresholds(unittest.TestCase):
    def test_real_median(self):
        for n in (12,32):
            m=n//2
            d=np.zeros((n,4,576),dtype=np.float32)
            d[:m,:,101]=1.
            d[m:,:,230]=np.nextafter(np.float32(1.),np.float32(2.))
            v=je.fit(d)
            self.assertTrue((v>1).all() and (v<d[-1,:,230]).all())
            self.assertEqual(je.events(d[0],v)[1].sum(),0)
            self.assertEqual(je.events(d[-1],v)[1].sum(),4)

    def test_separate(self):
        d=np.zeros((4,576),np.float32)
        m=np.ones(4)
        d[2,:3]=1.5;d[3,3:6]=1.5
        a,c=je.events(d,m)
        self.assertEqual(a["local"].max(),0)
        self.assertEqual(a["any"].max(),3)
        self.assertEqual(c.sum(),6)
        d[1,2]=1.5
        self.assertEqual(je.events(d,m)[0]["local"].max(),1)

    def test_no_switching_pairs(self):
        d=np.zeros((4,576),np.float32)
        d[:2,3]=1.5;d[2:,5]=1.5
        m=np.ones(4)
        val,_=je.events(d,m)
        self.assertEqual(val["local"].max(),1)
        d[:2,5]=1.5
        self.assertEqual(je.events(d,m)[0]["local"].max(),2)

    def test_tied_peaks(self):
        d=np.ones((4,576),np.float32)
        self.assertEqual(je.events(d,np.ones(4))[1].sum(),0)
        self.assertEqual(je.events(d,np.zeros(4))[0]["local"].sum(),6*576)

    def test_trace(self):
        group,parent=arm_inputs()
        x=np.zeros((4,576),np.float32);x[1:3,45]=2.
        counts=defaultdict(Counter);pairs=defaultdict(Counter)
        out=list(je.derive(x,np.ones(4),group,parent,(),counts,pairs))
        self.assertEqual([a["branch"] for a in out],["H","L","H","L"])
        self.assertEqual(sum(r["exclusive"] for r in pairs.values()),2)
        group[je.bi.LOW]["order"]=2
        with self.assertRaises(AssertionError):list(je.derive(x,np.ones(4),group,parent,(),counts,pairs))


if __name__=="__main__":unittest.main()
