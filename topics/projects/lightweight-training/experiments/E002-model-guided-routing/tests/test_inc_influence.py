"""Synthetic verification of V6 cross-window identities and offline denominators."""
from unittest import TestCase

import numpy as np
import torch

from e002 import inc_influence_check as c, inc_influence as w


class V6Tests(TestCase):
    def test_brute_full_vs_factorized(self):
        rng = torch.Generator().manual_seed(798)
        q,r = [{k:torch.randn(32,40,generator=rng).bfloat16() for k in "qkv"} for _ in range(2)]
        split = w.op.window_influence(q,r,heads=4,window=4)
        c.physical(split,8,28)
        for src in (1,3,6):
            recv = list(sorted(set(range(8))-{src}))
            oracle = w.brute(q,r,[src],recv,heads=4,window=4)
            for k,v in oracle.items():
                self.assertAlmostEqual(split[0][k][src],v,places=5)
        ids,recv = [0,2],[3,5,7]
        direct = w.brute(q,r,ids,recv,heads=4,window=4)
        joint = w.op.joint_influence(q,r,ids,recv,heads=4,window=4)
        c.physical(joint,1,12)
        for k,v in direct.items():
            self.assertAlmostEqual(joint[0][k][0],v,places=5)
        # The donor's queries never enter.
        old = r["q"]
        r["q"] = torch.zeros_like(old)
        self.assertEqual(w.op.window_influence(q,r,heads=4,window=4),split)

    def test_cell_order_and_zero_limit(self):
        p = np.arange(576)
        layout = c.window_layout(p)
        self.assertEqual(layout[7].tolist(),[r*24+j for r in range(4,8) for j in range(4,8)])
        self.assertEqual(layout[-1,-1],575)
        x = np.zeros(576)
        x[layout[24,-4:].astype(int)] = [1,1,1,.6]
        x[1] = -1.e-5
        scores = c.local({k:list(x) for k in w.BASIC})
        self.assertAlmostEqual(scores["h7"][24],.9)
        self.assertEqual(scores["h16"][0],0.)
        x[1] = -.01
        with self.assertRaises(Exception):
            c.local({k:list(x) for k in w.BASIC})

    def test_rank_and_hit(self):
        cov = np.zeros(36)
        cov[[2,5,30]] = [.2,.3,.5]
        score = np.zeros_like(cov)
        score[[2,4,30,35]] = 1.
        d = c.target(score,cov)
        self.assertEqual((d["top3"],d["area1"],d["area3"],d["top_tie"]),("2 4 30",.2,.7,1))
        score[33] = 3.
        d = c.target(score,cov)
        self.assertEqual((d["leader"],d["hit1"],d["hit3"]),(33,0,1))

    def test_probes_and_error(self):
        tap = "24"
        probe = {k:.3 for k in ("k","v","kv","mass_old","mass_new")}
        data = dict(single={k:[0.]*21+[.3]+[0.]*14 for k in probe})
        self.assertEqual(c.probes(dict(single=probe),tap,data,False,True)["single"],0.)
        probe["k"] = .299
        with self.assertRaises(Exception):
            c.probes(dict(single=probe),tap,data,False,True)

    def test_independent_region_scales(self):
        basic = {k:[.3]*576 for k in w.BASIC}
        packet = dict(basic=basic,windows={},joint={"t":{},"p":{}})
        for j,t in enumerate(c.TAPS,1):
            packet["windows"][t] = ({k:(j*np.arange(1.,37)).tolist() for k in w.FAMILIES}, {})
            for g,z in zip(("t","p"),(2.,3.)):
                packet["joint"][g][t] = ({k:[j*z] for k in w.FAMILIES}, {})
        cov = np.zeros(576)
        cov[-1] = 1.
        trial = dict(eligible=True,truth=[1,2],placebo=[0,3])
        z = list(c.cases({},cov,trial,"match",dict(visible=packet,normal=packet)))
        self.assertEqual(len(z),64)
        d = {(row["signal"],row["tap"]):row for row in z}
        a = d["kv","all"]
        self.assertEqual((a["leader"],a["hit1"],a["area3"]),(35,1,1.))
        self.assertAlmostEqual(a["Tv"],2.5/18.5)
        self.assertAlmostEqual(a["JTv"],2./18.5)
        self.assertAlmostEqual(a["JPn"],3./18.5)
        self.assertEqual(d["h7","all"]["JTv"],"")
        self.assertEqual(d["kv","24"]["JTv"],6.)
        packet["joint"] = {}
        off = list(c.cases({},cov,dict(eligible=False),"wrong",dict(visible=packet,normal=packet)))
        self.assertTrue(all(x["Tn"]==x["JTv"]=="" for x in off))
