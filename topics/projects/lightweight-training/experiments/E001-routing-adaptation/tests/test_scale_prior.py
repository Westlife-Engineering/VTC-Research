import unittest
import numpy as np
from lt import scale_prior as sp


class TestPrior(unittest.TestCase):
    def test_slope(self):
        r=sp.regression([-1,-.5,0,.5,1],[5,4,3,2,1],500)
        for k in ("slope","slope_lo","slope_hi","slope_loo_min","slope_loo_max"):
            self.assertAlmostEqual(-2,r[k])
        self.assertAlmostEqual(r["pearson"],-1)

    def test_degenerate(self):
        x=sp.regression([1]*7,list(range(7)),30)
        self.assertIsNone(x["slope"])
        self.assertEqual(x["slope_draws"],0)
        r=sp.regression(list(range(7)),[0]*7,30)
        self.assertEqual(r["slope"],0)
        self.assertIsNone(r["pearson"])
        with self.assertRaises(ValueError):
            sp.regression([1.,2.,3.,float("nan")],[0,2,4,6])

    def test_uneven(self):
        data={}
        counts={str(i):dict(delta_last=i/10) for i in range(7)}
        rows=[dict(category=p,visibility=g) for p in counts
              for g in sp.PANELS[1:] for _ in range(1+int(p))]
        x=np.array([counts[r["category"]]["delta_last"] for r in rows])
        for m in sp.MODES:
            for t in sp.STEPS:
                signal=np.arange(len(rows))+(t==672)*(.5+3*x)
                if m=="new":
                    signal+=x+(t==672)*(2*x-.5)
                data["a",m,t]=dict(vis_score=signal,vis_alarm=signal>0)
        _,out=sp.measures(data,rows,counts,nets=("a",),draws=70)
        y={(r["contrast"],r["state"]):r for r in out if r["outcome"]=="margin"}
        for g in sp.PANELS:
            self.assertAlmostEqual(y["new_minus_camera_change",g]["slope"],2)
            self.assertAlmostEqual(y["camera_minus_replay_change",g]["slope"],0)
            self.assertAlmostEqual(y["new_minus_camera_576",g]["slope"],1)
            self.assertEqual(y["new_minus_camera_change",g]["products"],7)

    def test_extreme(self):
        probs=sp.outcomes(dict(vis_score=[-1e4,0,1e4],vis_alarm=[0,0,1]))["probability"]
        np.testing.assert_allclose(probs,[0,.5,1])

