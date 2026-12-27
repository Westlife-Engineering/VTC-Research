"""Synthetic intervention checks using the G30 fixture."""
import unittest
from collections import defaultdict,Counter
import numpy as np
from test_layer_drop import fixture, sample
import spatial_gate as a
from stage_spatial_gate import design


class SpatialGate(unittest.TestCase):
    def test_symmetric(self):
        rng=np.random.default_rng(283)
        z=rng.normal(size=(7,4,576))
        keep=z.copy()
        v=a.fields(z)
        np.testing.assert_equal(z,keep)
        for key,seq in v.items():
            rows=z.copy()
            if key in ("move8","move_pair","middle_move8"):
                rows[:,1]=np.roll(rows[:,1],288,axis=1)
            if key in ("move_m","move_pair"):
                rows[:,0]=np.roll(rows[:,0],288,axis=1)
            if key.startswith("middle"):rows=rows[:,1:]
            if "peaks" in key:rows=np.sort(rows,axis=2)
            np.testing.assert_allclose(seq,a.reduce(rows.mean(1)),atol=1.e-14,rtol=1.e-14)
        z[0,0,0]=np.nan
        with self.assertRaises(AssertionError):a.fields(z)

    def test_both_directions(self):
        z=np.zeros((3,4,576))
        z[0,0:2,0]=1;z[0,2:,1]=1
        for i in range(4):z[1,i,2*i:2*i+2]=1
        v=a.fields(z)
        np.testing.assert_equal(v["original"],[.5,.25,0])
        np.testing.assert_equal(v["peaks"],[.3125,1,0])

    def test_merger_absent(self):
        rng=np.random.default_rng(63)
        n=rng.uniform(size=(12,4,576)).astype(np.float32)
        def calc(x):
            m,w=a.fit(x,a.d.learn(x)[0][2]["all"])
            return w,a.decisions(x[0],m)
        p,v=calc(n)
        n[:,0]=0
        q,u=calc(n)
        for mode in a.MODES:
            if mode.startswith("middle"):
                self.assertEqual(p[mode],q[mode])
                # The third value is exclusively a diagnostic against the original
                # FOUR-field scale. It must use its own baseline, which was modified.
                self.assertEqual(v[mode][:2]+v[mode][3:],u[mode][:2]+u[mode][3:])
                for against,choice in ((p,v),(q,u)):
                    full=against["original"]
                    f=(choice[mode][3]-full["loc"])/full["spread"]/a.old.MAD_TO_SD
                    self.assertEqual(choice[mode][2],f>=a.old.RISK_THRESHOLD)
        self.assertNotEqual(p["original"],q["original"])

    def test_pipeline(self):
        rng=np.random.default_rng(37)
        n=rng.uniform(size=(12,4,576)).astype(np.float32)
        fits,*_=a.d.learn(n)
        model,_=a.fit(n,fits[2]["all"])
        counts=defaultdict(Counter)
        for i in range(6):
            f=np.full((4,576),float(i%2),np.float32)
            item=sample(i)
            group=fixture(item,f,fits)
            base={v["arm"]:v for v in a.d.derive(item,f,fits,group,Counter())}
            new=list(a.derive(item,f,model,group,base,counts))
            self.assertEqual([v["arm"] for v in new],a.ARMS)
            for r in new:
                self.assertEqual(r["branch"],"H" if i%2 else "L")
                actual=group[2 if r["action"]=="j12_joint" else 0][r["action"]]
                self.assertTrue(all(actual[k]==r[k] for k in a.d.bi.SOURCE))
        self.assertEqual(sum(t["images"] for t in counts.values()),84)
        self.assertEqual(sum(t["flip"] for t in counts.values()),0)

    def test_design(self):
        pairs,facts=design()
        self.assertEqual(len(facts),13)
        self.assertEqual(len(a.ARMS),14)
        for arm,(m,h) in a.SPECS.items():
            self.assertIn((arm,a.BASES[h]),pairs)
            self.assertIn((arm,"P61-160510"),pairs)
            self.assertTrue(all(len(set(x))==4 for x in facts.values()))


if __name__=="__main__":unittest.main()
