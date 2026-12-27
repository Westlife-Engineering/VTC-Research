"""Check the quantities used for cross-protocol screening without opening raw runs."""
from unittest import TestCase
import allocation_frontier as review
from allocation_frontier import f


class Cost(TestCase):
    def test_vision(self):
        for name, v, k in (("coarse", 576, 144), ("336",576,144),
                           ("392",784,196),("residual",768,192),("blur",768,192)):
            z = review.shape(review.lm_cost("m97_"+name))
            self.assertEqual((z["vision_rows"], z["k"]), (v,k))
            self.assertEqual(z["vision_layer_rows"], 32*v)
            self.assertEqual(z["vision_global_pairs"], 4*v**2)
            self.assertEqual(z["lm_layer_rows"], 28*(37+k))
            self.assertEqual(z["bank_features_B32"], 0)

    def test_mean(self):
        for layout in ("static","dp","uniform","gain","shift","risk"):
            z = review.shape(review.lm_cost("m104_"+layout+"_mean"))
            self.assertEqual((z["vision_rows"],z["k"]), (2304,192))
            n = 32 if layout=="risk" else 0
            self.assertEqual(z["bank_features_B32"], n*576*3584*2)
            self.assertEqual(z["retrieval_MAC32"], n*576**2*3584)

    def test_stages(self):
        def route(x,y):
            return review.binary_cost("id", {"id":dict(first=x, second=y, joint="and", VisA=800, MVTec=320)})
        x = route("d16","AP192")
        self.assertEqual((x["taps"],x["all_paths_B32"]), ("16",32*f.MID))
        self.assertEqual(x["mandatory_lm_calls_A"],1120)
        y = route("d8","d16")
        self.assertEqual((y["max_blocks"],y["mandatory_lm_calls_A"],y["all_paths_B32"]), (16,0,64*f.MID))
        w = route("d8d16",f.P)
        self.assertEqual(w["taps"],"8|16|24")
        self.assertEqual(w["all_paths_B32"], 32*(f.MERGE+3*f.MID))


class Dominance(TestCase):
    def test_boundary(self):
        ref = (228,447,20,44,439,5)
        ok = (218,431,26,43,427,7)
        self.assertTrue(f.guard(ok,ref))
        for j in range(6):
            bad = list(ok)
            bad[j]+=1 if j in (2,5) else -1
            self.assertFalse(f.guard(bad,ref))

    def test_ties(self):
        q = (228,447,20,44,439,5)
        t = f.vector(q,10,11)
        p = f.witnesses(dict(a=t,b=t,c=f.vector(q,10,12),d=f.vector(q,9,13)))
        self.assertEqual(p,dict(a=[],b=[],c=["a","b"],d=[]))
