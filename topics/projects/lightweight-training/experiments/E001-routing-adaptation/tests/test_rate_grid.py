import inspect
import unittest

import numpy as np

from lt import fit_choice as fc, fit_probe as fp, rate_probe as rp, rate_grid as rg


class Rates(unittest.TestCase):
    def test_parser_and_reuse(self):
        self.assertEqual(inspect.getsource(fp.evaluate),inspect.getsource(rp.evaluate))
        self.assertEqual(rp.owner("m512","base",96),"A1-m512")
        self.assertEqual(rp.owner("t320","base",192),"A6-original-t320")
        for stage,mode,t in (("select","base",192),("select","constant",384),
                             ("recheck","constant",336),("select","tail_cosine",288),
                             ("select","warm_constant",24),("recheck","slow",0)):
            with self.assertRaises(ValueError):
                rp.plan(stage,"m512",mode,t)
        for a in rp.ARCHES:
            for m in ("slow","fast"):
                for s in rp.STEPS:
                    c = rp.plan("select",a,m,s)
                    self.assertEqual(c["panels"],["a6_select",rp.ANCHOR])
                    with self.assertRaises(ValueError):
                        rp.precheck(dict(c,action="train"))

    def test_decisions(self):
        weights = fc.product_matrix(list(range(12)),draws=70)
        data = {(a,m,t):{"ce":np.ones(12)} for a in rp.ARCHES for m,t in rg.ALL}
        data["m512","fast",96]["ce"] *= .6
        data["m512","base",384]["ce"] *= .6
        data["m128","slow",192]["ce"] *= .4
        data["m128","fast",192]["ce"] *= .4
        pts,decisions,required = rg.choose(data,weights)
        kept = {(r["arch"],r["policy"]):(r["mode"],r["step"]) for r in decisions}
        self.assertEqual(kept["m512","nine"], ("fast",96))
        self.assertEqual(kept["m512","three"],("base",384))
        self.assertEqual(kept["t320","nine"],("base",96))
        self.assertEqual(kept["m128","nine"],("slow",192))
        self.assertIn(("m128","base",0), required)
        self.assertNotIn(("m128","fast",192), required)
        self.assertEqual(len(pts),48)

    def test_policy_interaction(self):
        rows = [dict(visibility=("normal","visible","invisible","visible")[i%4]) for i in range(96)]
        w = fc.product_matrix([i//4 for i in range(96)],draws=70)
        def make(a,m):
            obs = {k:np.ones(len(rows)) for k in ("hit","brier","vis_ce","type_ce","loc_ce","singles",
                        "joint_strict","vis_alarm","loc_hit","type_hit","ce")}
            if m=="fast":
                obs["ce"] *= .5 if a=="m512" else .75
                obs["singles"] *= 0
            return obs
        data = {(a,m,t):make(a,m) for a in rp.ARCHES for m,t in rg.ALL+(("base",0),)}
        _,choice,_ = rg.choose(data,w)
        cp = rg.paired(data,rows,choice,w)
        a = next(r for r in cp if r["contrast"]=="rate_interaction" and
                 r["arch"]=="t320" and r["metric"]=="ce")
        for f in ("delta","lo","hi"):
            self.assertAlmostEqual(a[f],.25)
        b = next(r for r in cp if r["contrast"]=="nine_vs_three" and r["metric"]=="singles")
        self.assertEqual((b["up"],b["down"]),(0,48))

