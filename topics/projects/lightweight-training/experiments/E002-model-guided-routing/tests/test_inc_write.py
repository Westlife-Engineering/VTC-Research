"""Check V5 physical identities, response ratios and paired transition denominators."""
from collections import defaultdict
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch

from e002 import inc_write as w, inc_write_check as audit, inc_write_profile as profile


class TestWrite(TestCase):
    def test_bit_order_and_pairing(self):
        self.assertEqual(tuple(w.BITS.values()),("0000","1111",*(f"{i:04b}" for i in range(1,15))))
        cases = [dict(arm="x",pair_id="i"),dict(arm="r",pair_id="j")]
        other = [dict(arm="0101")]
        graph = {(i,s):[dict(placebo=p)] for i in ("i","j") for s,p in (("R1","j"),("R2",i))}
        self.assertEqual(audit.normalize(cases,[],other,graph),1)
        self.assertEqual(cases,[dict(arm="0000",pair_id="i",same_p=0),dict(arm="1111",pair_id="j",same_p=1)])
        self.assertEqual(other,[dict(arm="0101")])

    def test_bind_physical(self):
        test = w.Writes()
        states = {g:{b:torch.full((1,3584),int(b,2),dtype=w.vi.BF) for b in w.vi.BITS} for g in ("t","p")}
        trace = dict(s9={"hashes":{"a":{"z":"z"}}},variants={
            g:{b:dict(u=w.tensor_digest(d),mean_abs=int(b,2),median_abs=int(b,2),changed_rows=int(b!="0000"))
               for b,d in cells.items()} for g,cells in states.items()})
        args = (None,None,None,True,dict(readable=[34],truth=[],placebo=[]),dict(query_sha="z"))
        with patch.object(w.vi,"encode",return_value=("ref",states,trace)):
            ref,inputs,_ = test.tower(*args)
            self.assertEqual(ref,"ref")
            for g,(out,proof) in inputs.items():
                x,y = (w.tensor_digest(out[k]) for k in ("x","r"))
                self.assertIs(out["r"],states[g]["1111"])
                doses = test.validate(proof,None,x,y,None,None,None,g)
                self.assertEqual(doses["1010"]["A"],10)
                with self.assertRaises(Exception):
                    test.validate(proof,None,y,x,None,None,None,g)
            states["p"]["1110"][0,0]+=1
            with self.assertRaises(Exception):
                test.tower(*args)

    def test_unshared_support_shared_u(self):
        rows = [dict(model="ad",pair_id="x",view_id="i",region="t",support=s,arm="1001",sha="exact")
                for s in ("R1","R2")]
        self.assertEqual(audit.cross_check(rows,{"x"},"arm",("sha",)),1)
        rows[-1]["sha"]="different"
        with self.assertRaisesRegex(Exception,"same P U changed"):
            audit.cross_check(rows,{"x"},"arm",("sha",))
        self.assertEqual(audit.cross_check(rows,set(),"arm",("sha",)),0)

    def test_ratios(self):
        z,ok = profile.contrast(np.array([[[1,2],[3,4]],[[0,0],[0,0]],[[6,3],[4,2]]]))
        np.testing.assert_array_equal(ok,[1,0,1])
        np.testing.assert_allclose(z["delta"],[np.log(2/3),np.nan,0],atol=1e-12)
        np.testing.assert_allclose(z["W"],[0,np.nan,.5])
        with self.assertRaises(Exception):
            profile.contrast(-np.ones((1,2,2)))
        self.assertEqual(len(list(profile.transitions())),len(set(profile.transitions())))

    def test_paired_missingness(self):
        ids = list("abcd")
        pairs = {i:dict(product=["A","B","C","C"][k]) for k,i in enumerate(ids)}
        data = {}
        for i in ids:
            for m in ("ad","qwen"):
                for s in ("R1","R2"):
                    for t in w.vi.STAGES:
                        for g in ("t","p"):
                            for r in ("visible","normal"):
                                x = 1.+(r=="visible" and g=="t" and m=="ad")
                                drop = (t=="h32" and i=="a" and m=="ad") or (t=="z" and i=="d" and m=="qwen")
                                data[(m,s,i,r),t,g] = (x,x*int(not drop))
        tabs = profile.analyze(ids,pairs,data,draws=20)
        sel = [z for z in tabs["profile"] if z["tap"]=="z" and z["model"]=="ad-qwen"
               and z["metric"]=="W" and z["dose"]=="median_abs" and z["support"]=="R1"]
        cols = {row["minus"]:row for row in sel}
        self.assertEqual(cols["h32"]["n"],2)
        self.assertEqual(cols[""]["n"],3)
        self.assertEqual(cols[""]["value"],.5)
        self.assertEqual(cols["h32"]["value"],0.)
