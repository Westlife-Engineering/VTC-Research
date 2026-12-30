import unittest

import numpy as np

from e002 import inc_intercell_stats as stats


class IntercellEffects(unittest.TestCase):
    def test_interaction_and_signs(self):
        x = dict(zip(stats.ARMS,(10,2,7,3,4,11),strict=True))
        self.assertEqual(stats.effects(x),{"11-mask":6,"11-10":3,"01-00":1,"11-value":-1,"interaction":2})
        x["01"] = 5
        self.assertEqual(stats.effects(x)["interaction"],0)

    def test_endpoint_identity_and_donor(self):
        p = np.full(8,-np.log(8.))
        row = dict.fromkeys(stats.IDENTITY+stats.RESPONSE,"0")
        row.update(model="ad",menu="base",pair_id="p",role="N",arm="00",code=stats.j8.CODES[0],
                   truth=stats.j8.NONE,actual=stats.j8.NONE,correct="1",replay="1",reused="0")
        row.update({"logp_"+k:str(x) for k,x in zip(stats.j8.CODES,p)})
        ref = {("ad",a,"base","p","N"):dict(row,p=p,gate=g) for a,g in (("111","1"),("000","0"))}
        key,_ = stats.validate(row,ref)
        self.assertEqual(key,("ad","00","base","p","N"))
        for corrupt in (dict(donor_pair="q"),dict(gate="1"),dict(rank1="1"),dict(arm="11")):
            with self.assertRaises(ValueError):
                stats.validate(dict(row,**corrupt),ref)

    def test_both_menus_and_subtraction_before_sign(self):
        edge = dict(left="a",right="b",A=stats.j8.CODES[0],B=stats.j8.CODES[1])
        data = {}
        for m in stats.j8.MENU:
            for side in stats.j8.ROLE:
                # Only shift has a normal preference stronger than the visible preference.
                v = 2 if side=="V" else 3 if m=="shift" else 1
                for idx,pid in enumerate(("a","b")):
                    p = np.zeros(8)
                    p[idx] = v
                    data["ad","11",m,pid,side] = dict(p=p,correct="1",rank1="1",actual=stats.j8.CODES[idx])
        scores = stats.k7.edge_values(data,[edge],"ad","11")
        i = stats.k7.METRICS.index("corrected_both")
        self.assertEqual([scores[m][0,i] for m in stats.k7.MENUS],[1,0,0])
        self.assertEqual(scores["joint"][0,stats.k7.METRICS.index("both")],1)
        self.assertEqual(scores["base"][0,stats.k7.METRICS.index("both_minus_normal")],0)

    def test_product_draws_and_transitions(self):
        # Same paired effect by model, including one gain and one loss on every product.
        old = np.tile([0.,1.,0.],18)[:,None]
        new = np.tile([1.,0.,1.],18)[:,None]
        vectors = {(m,a):{"joint":new if a=="11" else old} for m in stats.j8.MODELS for a in stats.ARMS}
        out = {k:[] for k in ("main","transitions","effects","products")}
        stats.compare(vectors,np.ones(54,dtype=bool),dict(role="V",subset="all",menu="joint"),
                      ("correct",),list(range(18)),np.repeat(np.arange(18),3),np.full(54,1./3),out)
        by = {r["model"]:r for r in out["effects"] if r["contrast"]=="11-mask"}
        for k in ("value","lo","hi"):
            self.assertEqual(by["ad-qwen"][k],0.)
            self.assertAlmostEqual(by["ad"][k],1./3)
        row = out["transitions"][0]
        self.assertEqual((row["before"],row["after"],row["gained"],row["lost"]),("mask","11",36,18))

    def test_wrong_to_wrong_answers_preserved(self):
        vectors = {(m,a):{"joint":np.zeros((1,1))} for m in stats.j8.MODELS for a in stats.ARMS}
        data = {(m,a,menu,"p","V"):dict(question_id="q",actual="AK" if a=="mask" else "CH")
                for m,a in vectors for menu in stats.j8.MENU}
        rows = []
        stats.changes(vectors,[dict(pair_id="p")],("correct",),rows,data,"V")
        self.assertEqual((rows[0]["correct_delta"],rows[0]["shift_changed"]),(0,1))
        self.assertEqual((rows[0]["base_before"],rows[0]["base_after"]),("AK","CH"))

    def test_integer_indices_are_not_a_mask(self):
        with self.assertRaises(ValueError):
            stats.compare({},np.array([1,0]),{},(),[],[],[],{})


if __name__=="__main__":
    unittest.main()
