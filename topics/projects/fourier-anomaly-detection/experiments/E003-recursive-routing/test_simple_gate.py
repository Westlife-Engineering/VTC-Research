import unittest
import numpy as np
import simple_gate as g


class Simple(unittest.TestCase):
    def test_exact_statistics(self):
        rng=np.random.default_rng(42)
        for n in (12,32):
            for x in (rng.random((n,4,576),dtype=np.float32),np.zeros((n,4,576),np.float32)):
                model,info=g.learn(x)
                for b,idx in g.bg.KEEP.items():
                    fit,est=model[b]
                    for v in ("pkb_tail","second_tail"):
                        self.assertEqual(info[b][v]["order"],n-n//20)
                        self.assertLessEqual(info[b][v]["high"],n//20)
                    source=g.ref.estimate(np.take(x,idx,axis=1))
                    for m in x[::4]:
                        q=m[list(idx)]
                        expected=g.ref.route(q,source)
                        z=g.bg.old.standardize(q[None].astype(float),fit["layers"]).mean(1)
                        values=g.raw(z)
                        self.assertEqual(values["second"][0],sorted(z[0])[-2])
                        high,score=g.classify(est["pkb"],values["pkb"])
                        self.assertEqual(score[0],expected[2]["PKB0131"])
                        self.assertEqual(bool(high[0]),expected[0]=="H")

    def test_flats_and_bounds(self):
        y=np.zeros((3,576))
        y[:,0]=4;y[0,1]=2;y[1,1]=4
        r=g.raw(y)
        np.testing.assert_array_equal(r["second"],[2,4,0])
        np.testing.assert_array_equal(r["no_mean"],[2.625,4.,1.25])
        np.testing.assert_array_equal(r["pkb"],g.bg.old.pooled_risk(y)[0])
        np.testing.assert_array_equal(r["no_max"],r["second"]+y.mean(1)/16.)
        flag,_=g.classify({"tail":2.},r["second"])
        np.testing.assert_array_equal(flag,[False,True,False])

    def test_boundary_behavior(self):
        x=np.array([1.255*g.bg.old.MAD_TO_SD])
        self.assertEqual(g.classify(dict(mad=(np.array([0.]),np.array([1.]))),x)[0][0],
                         x[0]/g.bg.old.MAD_TO_SD>=1.255)


if __name__=="__main__":
    unittest.main()
