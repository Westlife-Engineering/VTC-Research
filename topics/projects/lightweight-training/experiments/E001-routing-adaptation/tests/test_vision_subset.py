import unittest
from unittest.mock import patch
from lt import vision_subset as subset
from lt import vision_position as vp


class Subset(unittest.TestCase):
    def test_disjoint_key_and_complement(self):
        with patch.dict(vp.PLANS):
            original=vp.PLANS.copy()
            self.assertFalse(set(original)&set(subset.PLANS))
            keys=set()
            for plan,(axis,indices) in subset.PLANS.items():
                subset.install(plan)
                subset.install(plan)
                key=vp.cache_key("sample","0"*64,plan)
                keys.add((axis,tuple(key["blocks"])))
                self.assertEqual(key["blocks"],list(indices))
                self.assertEqual(key["axis"],axis)
                self.assertEqual(len(indices),1 if plan.startswith("only") else 3)
            self.assertEqual(len(keys),16)
            for i in vp.GLOBAL:
                for axis in ("h","v"):
                    a,b=[set(vp.PLANS[f"{op}{i}_{axis}"][1]) for op in ("only","omit")]
                    self.assertFalse(a&b)
                    self.assertEqual(a|b,set(vp.GLOBAL))
        self.assertEqual(original,vp.PLANS)

    def test_protocol(self):
        c=dict(vision_position="only7_h",vision_subset=subset.VERSION,action="prepare",k=64,
               panels=["dev1","dev2"],stop=None,side=448,taps=[16],slots=[0],ref_k=[16],
               require_cache=False,deterministic=True,label="Z9-cache-only7_h",routes=["wide"])
        with patch.dict(vp.PLANS):
            for bad in (dict(k=16),dict(core_context="cross"),dict(vision_position="identity"),
                        dict(vision_position="only6_h",label="Z9-cache-only6_h"),dict(stop=8)):
                with self.assertRaises(ValueError):
                    subset.activate({**c,**bad})
            subset.activate(c)
            v=dict(c,action="eval",routes=["vp_fixed","vp_active"],adapter="z9_only7_h_m512",
                   label="Z9-only7_h-m512",init="state",arch="m512",require_cache=True,
                   fields=["vis","type","loc","binding"],micro_eval=4)
            subset.activate(v)
            with self.assertRaises(ValueError):
                subset.activate(dict(v,feature="map"))
            with self.assertRaises(ValueError):
                subset.install("global_h")

