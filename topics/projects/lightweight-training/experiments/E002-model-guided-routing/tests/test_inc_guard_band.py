"""T6 CPU tests. They need no data, GPU, temporary file or network access."""
import itertools
import unittest

import numpy as np

from e002 import inc_guard_band as gb
from e002 import inc_guard_band_stats as st


def signal(token,g,h,c="C1"):
    return dict(token=token, g=g, h=h, gm=4., hm=4., cut=3., product="P", camera=c)


class GuardBand(unittest.TestCase):
    def test_fixed_cut_and_strict_alarm(self):
        f = dict(m_mean=0., m_sd=1., g16_median=4., g16_mean=3., g16_sd=4., h16_median=4.,
                 original_t10=2., original_t5=2., g16_t10=3., g16_t5=3.)
        row = dict(product="p", camera="C1", batch="b", g16="3", h16="1",
                   bin="", code="", support_view="s", view_id="view",
                   base10="0", base5="0", hit10="0", hit5="0")
        exits = {("R1","id",r,a):dict(row,call=int(a in ("all20","all28")))
                 for r in gb.ROLES for a in gb.CONTROLS}
        raw = {("R1","id","core12.pool"):dict(v=2., n=2.)}
        samples = gb.features(["id"], "R1", {("R1","b","p"):f}, exits, raw)
        self.assertEqual(samples["id","V"]["cut"], 3.)
        self.assertEqual(samples["id","V"]["score"], 2.)
        # Exact feature ties are fine for the action. A duplicate tie-break key must fail.
        with self.assertRaisesRegex(ValueError, "nonunique blind token"):
            gb.allocate(samples)
        exits["R1","id","N","all28"]["base10"] = "1"
        with self.assertRaisesRegex(ValueError, "m\\+g16 mismatch"):
            gb.features(["id"], "R1", {("R1","b","p"):f}, exits, raw)

    def test_pooled_exact_budget_label_blind_and_exhaustive(self):
        x = {"v1":signal("a",4,9), "v2":signal("b",3,1),
             "n1":signal("c",2,4), "n2":signal("d",1,3),
             "v3":signal("e",4,2,"C2"), "n3":signal("f",5,5,"C2"),
             "n4":signal("g",2,3,"C3"), "v4":signal("h",1,2,"C3")}
        calls, budget = gb.allocate(x)
        self.assertEqual([r["calls"] for r in budget], [2,2,0])
        self.assertEqual([r["added"] for r in budget], [1,0,0])
        self.assertEqual([calls[k]["guard"] for k in x], [1,1,0,0,1,1,0,0])
        self.assertEqual([calls[k]["high_h"] for k in x], [1,0,1,0,1,1,0,0])
        self.assertEqual(calls["n1"]["or_local"], 1)
        self.assertEqual(calls["n1"]["mix"], .5)
        self.assertEqual(calls["v2"]["append"], 1/3)
        for k in x:
            for a in ("append","append_draw","high_h"):
                self.assertGreaterEqual(calls[k][a], calls[k]["fixed28"])
        renamed = {k.swapcase():x[k] for k in reversed(x)}
        alt, _ = gb.allocate(renamed)
        self.assertEqual(calls,{k.swapcase():v for k,v in alt.items()})
        for arm, eligible, k in (("mix",list(x)[:4],2), ("append",list(x)[1:4],1)):
            permutations = list(itertools.combinations(eligible,k))
            for i in eligible:
                self.assertAlmostEqual(calls[i][arm], np.mean([i in p for p in permutations]))
        for r in budget:
            for a in ("mix","append","mix_draw","append_draw","high_h"):
                self.assertAlmostEqual(r[a], r["calls"])

    def test_missing_questions_and_geometry_only_followup(self):
        grade = dict(V_type_truth="", V_location_truth="A", N_type_truth="C", N_type="0")
        alarm = dict(alarm="1", fp="1", located="1")
        z = gb.evaluate(dict(V=1,N=0),"guard",alarm,alarm,grade)
        self.assertEqual((z["hit"],z["located"],z["joint"],z["type_correct"]),(1,1,None,None))
        self.assertEqual((z["V_visual"],z["V_no_type"],z["N_blocks"],z["fp"]),(28,1,16,0))
        z = gb.evaluate(dict(V=0,N=0),"g16",alarm,alarm,grade)
        self.assertEqual((z["N_binary"],z["N_type"],z["N_visual"],z["N_blocks"]),(0,1,28,32))
        self.assertEqual((z["n_type_wrong"],z["n_position"]),(1,1))
        z = gb.evaluate(dict(V=1,N=1),"all20",dict(alarm="1",fp="1",located=""),
                        dict(alarm="1",fp="1",located=""),dict(grade,V_location_truth=""))
        self.assertEqual((z["located"],z["V_visual"],z["N_visual"]),(None,20,40))

    def test_mix_uses_route_conditional_semantics(self):
        grade = dict(V_type_truth="D",V_type="1",V_location_truth="B",N_type_truth="B",N_type="0")
        d = dict(alarm="0",fp="1",located="0")
        g = dict(alarm="1",fp="0",located="1")
        mixed = gb.evaluate(dict(V=.25,N=.5),"mix",d,g,grade)
        self.assertEqual((mixed["hit"],mixed["joint"],mixed["n_type_wrong"]),(.75,.75,.5))
        self.assertEqual((mixed["V_visual"],mixed["N_visual"],mixed["N_blocks"]),(28.,28.,24.))
        append = gb.evaluate(dict(V=.25,N=.5),"append",d,g,grade)
        self.assertEqual((append["hit"],append["joint"],append["V_blocks"]),(0.,0.,20.))

    def test_intersection_union_and_variable_qs_denominator(self):
        a, b = np.array([.5,1,np.nan]), np.array([.25,0,np.nan])
        np.testing.assert_equal(st.combine(a,b,"joint"), [.125,0,np.nan])
        np.testing.assert_equal(st.combine(a,b,"fp"), [.625,1,np.nan])
        with self.assertRaises(ValueError):
            st.combine(a,np.ones(3),"fp")
        w = np.array([[1,1],[2,0],[0,2],[1,1]])
        report = st.paired(a, b, np.array([0,0,1]), w)
        self.assertEqual((report["n"],report["draws"],report["contrast"]),(2,2,.625))
        with self.assertRaises(ValueError):
            gb.index([dict(k="x"),dict(k="x")],lambda z:z["k"])
