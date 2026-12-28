import unittest
import numpy as np

from lt import coverage_effect as ce


class TestCoverage(unittest.TestCase):
    def test_replay_not_a_photo(self):
        def item(i):
            return dict(category="cat",camera="C1",visibility="visible",rgb_sha256=i)
        rows = [item(i) for i in (1,2,3,1,4,1)]
        rows[4]["visibility"] = "normal"
        counts, events = ce.photos(rows)
        self.assertEqual((sum(counts.values()),sum(events.values())), (4,5))
        self.assertEqual(counts["cat","C1","global"],1)
        self.assertEqual(counts["cat","C1","pool"],2)
        self.assertEqual([ce.classify(i,j) for i,j in [(2,3),(1,2),(3,3)]],list(ce.STRATA))
        with self.assertRaises(ValueError):
            ce.classify(2,1)

    def test_cells_then_products(self):
        def make(p, group, val, n):
            return dict(product=p,stratum=ce.STRATA[group],visible=list(range(n)),
                        initial=1,added=0,repeated=0,**dict.fromkeys(ce.METRICS,val))
        cells = [make("a",0,2,2),make("a",0,4,1),make("a",1,1,1),
                 make("b",0,0,1),make("b",1,6,4),make("c",1,100,2)]
        weights = np.array([[1,1,1],[2,1,0],[0,0,3]])
        rows, estimates = ce.paired(cells,["a","b","c"],weights)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["filled_n"],3)
        np.testing.assert_allclose(estimates[:,0],[-2,-2/3,np.nan])

    def test_recover_partial_slope_with_cluster_weights(self):
        rng = np.random.default_rng(1)
        cells = []
        for p in (0,1,2):
            for i,c in enumerate(ce.CAMERAS):
                for j,r in enumerate(ce.fp.ROUTES):
                    x, b, k = rng.normal(size=3)
                    y = p*2+i*(p+1)+j*p+(p-1)*x+b*3+k*4
                    cells.append(dict(product=p,camera=c,route=r,added=x,initial=b,repeated=k,conditional=y))
        weights = np.array([[1,1,1],[0,0,3],[2,0,1]])
        slopes, n, df, ss = ce.slopes(cells,[0,1,2],weights,True)
        self.assertEqual((n,df),(3,24))
        self.assertGreater(ss,0)
        # Explicit row replication and product-specific indicators, independent of the block sums.
        for w,actual in zip(weights,slopes,strict=True):
            data = [c for c in cells for _ in range(w[c["product"]])]
            design = [[c["added"],c["initial"],c["repeated"]]+[
                float(c["product"]==i and (c["camera"] == v or c["route"] == v))
                for i in range(3) for v in (*ce.CAMERAS,*ce.fp.ROUTES)] for c in data]
            expected = np.linalg.lstsq(design,[c["conditional"] for c in data],rcond=None)[0][0]
            self.assertAlmostEqual(actual,expected)

    def test_no_residual_variation(self):
        data = [dict(product=p,camera="C1",route=r,added=i,initial=1,repeated=1,conditional=i)
                for p in (0,1) for i,r in enumerate(ce.fp.ROUTES)]
        w = np.ones((2,2))
        adjusted, n, df, ss = ce.slopes(data,[0,1],w,True)
        self.assertTrue(np.isnan(adjusted).all())
        self.assertEqual((n,df,ss),(0,0,None))
        np.testing.assert_allclose(ce.slopes(data,[0,1],w,False)[0],1.)

    def test_overlap_filters_and_counts(self):
        def c(product, stratum, initial, visible, route):
            return dict(product=product, stratum=ce.STRATA[stratum], initial=initial, visible=visible,
                        camera="C2", route=route, repeated=initial)
        data = [c("a",0,2,[0,1],"global"),c("a",1,1,[2],"div"),c("a",1,2,[3],"pool"),
                c("b",0,1,[4],"global"),c("b",1,1,[],"div")]
        report = {r["match"]:r for r in ce.overlap(data)}
        self.assertEqual(report["product"]["products"],1)
        self.assertEqual(report["product"]["pairs"],2)
        self.assertEqual(report["product+initial"]["pairs"],1)
        self.assertEqual(report["product+route"]["pairs"],0)
        self.assertEqual(report["product+initial+repeated"]["pairs"],1)

    def test_visible_only_and_alarm(self):
        cells = [dict(stratum="filled",product="a",initial=0,added=3,
                      visible=[0,1],normal=[2],invisible=[])]
        delta = np.array([[1,1,1,1,1],[0,0,0,-1,0],[0,0,0,0,-1]],float)
        vis, normal, invisible = list(ce.strata_summary(cells,delta))[:3]
        self.assertEqual((vis["strict_up"],vis["strict_down"],vis["conditional"]),(1,1,.5))
        self.assertEqual((normal["conditional"],normal["alarm_down"]),(None,1))
        self.assertEqual(invisible["alarm"],None)
        self.assertEqual((vis["observed_pre_zero"],vis["observed_post_zero"]),(1,0))


if __name__ == "__main__":
    unittest.main()
