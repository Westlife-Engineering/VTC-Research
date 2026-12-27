"""Compare physical bound to independent scalar reconstruction on synthetic matches."""
import unittest
import numpy as np
import two_cell_verify as tv
import two_cell_router as live


class Interval(unittest.TestCase):
    def test_witness(self):
        rng=np.random.default_rng(55)
        normal=rng.uniform(.01,.3,(12,4,576)).astype(np.float32)
        model=tv.sg.learn(normal)[0]["p"]
        fit=dict(layers=model[0]["layers"],mad=model[1]["no_mean"]["mad"])
        for n in (12,32):
            for rep in range(15):
                sim=rng.uniform(-1,1,(n,tv.maps.WIDTH)).astype(np.float32)
                idx=sorted(rng.permutation(n)[:8])
                rest=sorted(set(range(n))-set(idx))
                ideal=tv.simulation.simulate(sim,idx,model)
                prefix=sim[idx,576:].max(0).reshape(3,576,4)
                posted=sim[rest,576:].max(0).reshape(3,576,4)
                part=tv.maps.middle_only(sim,idx)
                self.assertEqual(live.bound(part,fit),ideal["upper"])
                ix=live.nominate(part,fit)
                sparse=posted[:,ix,:].reshape(3,8)
                val=sparse+rng.uniform(-.5,.5,sparse.shape).astype(np.float32)*live.ERR
                lo,hi=tv.explicit_interval(part,prefix,val,ix,model)
                self.assertEqual((lo,hi),live.interval(part,ix,prefix[:,ix,:].reshape(3,8),val,fit))
                d=tv.simulation.decide(lo,hi,ideal["risk"])
                self.assertEqual(d,live.decision(lo,hi))
                if d!="?": self.assertEqual(d,ideal["decisions"][tv.simulation.ACTIONS.index("upper4")])

    def test_mad_extreme(self):
        fit={"layers":(np.zeros((1,4,1)),np.full((1,4,1),.00001)),
             "mad":(np.array([0.]),np.array([.000001]))}
        part=np.zeros((4,576),np.float32)
        ix=live.nominate(part,fit)
        np.testing.assert_array_equal(ix,[0,1])
        x=np.ones((3,8),np.float32)
        self.assertEqual(live.interval(part,ix,x,x,fit),(0.,0.))
        with self.assertRaises(AssertionError):
            live.interval(part,ix,x,x+live.ERR*2,fit)


if __name__=="__main__":
    unittest.main()
