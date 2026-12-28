"""Exposure overlap invariants without any manifest or device dependency."""
from collections import Counter
from random import Random
import unittest

from lt.exposure_overlap import common, dist, modal, pc_hits, rearrange, exact_rank
from lt.text_audit import Model


def row(item,loc,camera="C1"):
    return dict(category="cap",camera=camera,code=item,loc=loc,visibility="visible")


class ExposureOverlap(unittest.TestCase):
    def test_common_denominator_and_ties(self):
        x,y,z=row("AK","left"),row("HS","right"),row("HS","left","C2")
        old=[x,y]*2
        new=[x,y,y,z]
        pairs=common(old,new,[x,y,z])
        self.assertEqual(pairs["code"]["n"],2)
        self.assertEqual(pairs["code"]["totals"],[1.,1.])
        self.assertEqual(pairs["joint"]["gain"],.5)
        self.assertEqual(pairs["joint"]["loss"],.5)
        self.assertEqual(pairs["loc"]["unique_n"],0)
        self.assertEqual(pc_hits(old,[x,y,z])["joint"]["seen"],2)
        self.assertEqual(pc_hits(new,[x,y,z])["joint"]["seen"],3)
        self.assertEqual(modal(Counter(), "HS"),0)

    def test_marginal_vs_joint(self):
        a,b=("AK","left"),("HS","right")
        c,d=("AK","right"),("HS","left")
        self.assertEqual(dist([a,b],[c,d]),1.)
        self.assertEqual(dist([a[0],b[0]],[c[0],d[0]]),0.)
        self.assertEqual(dist([a,b],[a,b,a,b]),0.)

    def test_shared_menu_and_fallback(self):
        a = ("Left","Right","No visible defect")
        b = a[::-1]
        old = Model("loc", [(a,"Left"),(a,"Right")],True)
        new = Model("loc", [(a,"Left"),(b,"Right")],True)
        hits = exact_rank((old,new), [(a,"Left"),(b,"Right")])
        self.assertEqual(hits["n"],1)
        self.assertEqual(hits["unique_n"],0)
        self.assertEqual(hits["totals"],[.5,1])
        self.assertEqual(hits["fallback_all"],[1,2])

    def test_menu_randomization(self):
        menu=("left","right","none","top","bottom")
        rng=Random(42)
        draws={rearrange(menu,"none",rng) for _ in range(100)}
        self.assertGreater(len(draws),1)
        self.assertTrue(all(m[2]=="none" and set(m)==set(menu) for m in draws))


if __name__=="__main__":
    unittest.main()
