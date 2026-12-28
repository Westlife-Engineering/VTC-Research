"""A12b. Synthetic trajectories, including a late winning peak."""
import unittest

import numpy as np

from lt import peak_screen as ps


class PeakScreen(unittest.TestCase):
    def test_budget(self):
        for name,stops,calls in [("center",(384,),0), ("top1_96",(96,96,384),3),
                                 ("top1_192",(192,192,384),3), ("stages",(96,192,384),5),
                                 ("top2_96",(96,384,384),5), ("full",(384,384,384),3)]:
            self.assertEqual(ps.BUDGET[name],(sum(stops),calls,stops.count(384)))

    def test_screen(self):
        result=ps.screen([[[1,3,2],[2,0,1],[3,1,2]],[[1,1,1],[0,2,0],[1,1,1]]])
        self.assertEqual({k:v.tolist() for k,v in result.items()},
            dict(center=[0,0],top1_96=[0,0],top1_192=[1,0],
                 stages=[2,0],top2_96=[2,0],full=[1,0]))

    def test_no_peeking(self):
        x=np.arange(9).reshape(1,3,3)
        y=x.copy()
        y[0,-1]=[8,7,6]
        for k in ("center","top1_96","top1_192","stages"):
            self.assertEqual(ps.screen(x)[k][0],ps.screen(y)[k][0])
        self.assertEqual(ps.screen(y)["top2_96"][0],1)
        self.assertEqual(ps.screen(y)["full"][0],2)

    def test_ties_use_canonical_order(self):
        p=ps.screen([[[1,2,0],[0,0,0],[0,0,0]]])
        self.assertEqual([p[k][0] for k in ("stages","top2_96")],[0,0])

    def test_grid(self):
        data={k:{"ce":np.array([4.,1.,4.]) if k[-2]=="fast" else np.array([1.,5.,2.])}
              for k in ps.pc.candidates()}
        w=np.array([[1,1,1],[3,0,0],[0,3,0]])
        choices=ps.choices(data,w)
        self.assertEqual(len(choices),24)
        self.assertEqual(len(list(ps.comparisons(choices))),32)
        for c in choices:
            self.assertEqual(c["nonzero"],c["updates"]-(ps.BUDGET[c["rule"]][2]
                            if c["schedule"]=="warm_cosine" else 0))
            if c["rule"]=="full":
                self.assertEqual((c["match_frequency"],c["p_fast"],c["terminal_gap"]),(1.,.5,0.))
        with self.assertRaisesRegex(ValueError,"keys"):
            list(ps.comparisons(choices[:-1]+choices[:1]))
        with self.assertRaisesRegex(ValueError,"paired"):
            ps.choices(data,np.eye(3))
        data.popitem()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            ps.choices(data,w)

    def test_bad_ce(self):
        for arr in (np.zeros((3,3)),np.full((2,3,3),np.nan),np.full((1,3,3),-1)):
            with self.assertRaisesRegex(ValueError,"finite"):
                ps.screen(arr)

