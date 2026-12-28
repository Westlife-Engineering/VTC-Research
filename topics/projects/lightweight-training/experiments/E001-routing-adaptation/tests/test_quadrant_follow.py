import copy
import unittest

from lt.quadrant_follow import contrast, quadrant, signal_hash, verify, summarize, answer


def result(scores, forced, actual):
    return dict(logits=scores, forced=forced, actual=actual, yes=False, type_ok=True, blank=0)


class Follow(unittest.TestCase):
    def setUp(self):
        self.item = dict(product="p", group="a", keys=[20,12,20,12], truth=1, subset="visible")
        self.pref = [1.5,0,-1,-0.5]
        self.a = result([3,2,1,0],0,-1)
        self.b = result([3,4,1,0],1,1)

    def test_flip(self):
        labels,rec = contrast(self.item,self.pref,self.a,self.b,1)
        self.assertTrue({"old_wrong","new_true","fewer","no_top_ties"} <= set(labels))
        scores = rec[2]
        self.assertEqual((scores["swing"],scores["forced_follow"],scores["actual_follow"]),(2,1,0))
        self.assertEqual(rec[3]["truth_actual"],[0,1,1,0])
        self.assertLess(scores["energy_shift"],0)
        _,reverse = contrast(self.item,self.pref,self.b,self.a,1)
        self.assertEqual(reverse[2]["forced_reverse"],1)
        self.assertEqual(reverse[2]["swing"],-2)

    def test_wrong_and_tie(self):
        tied = result([2,2,1,0],1,0)
        labels,rec = contrast(self.item,self.pref,tied,self.a)
        self.assertIn("wrong_more",labels)
        self.assertEqual(rec[2]["cue_vs_truth"],1)
        self.assertEqual(rec[2]["truth_strict"],0)
        self.assertEqual(rec[2]["truth_fraction"],-0.5)
        _,rec = contrast(self.item,[1,1,-1,-1],tied,self.a)
        self.assertNotIn("cue_margin",rec[2])

    def test_negative_and_bootstrap(self):
        item = dict(self.item, truth=-1, subset="normal")
        labels,rec = contrast(item,self.pref,self.a,self.b,1)
        self.assertEqual(labels,["normal"])
        self.assertNotIn("truth_actual",rec[2])
        _,other = contrast(dict(item,product="q",group="b"),self.pref,self.b,self.a,1)
        stats = summarize([rec,rec,other],500,123)
        self.assertEqual((stats["n"],stats["images"],stats["products"]),(3,2,2))
        self.assertEqual(stats["rates"]["swing"],[2/3,-2,2])

    def test_payload(self):
        idx = [0, 8, 127, 128, 255]
        self.assertEqual(quadrant(idx).tolist(),[0,1,1,2,3])
        row = dict(meta=dict(preference=self.pref,flip=None))
        for flip,bits in (("off",0),("x",1),("y",2),("xy",3)):
            p = [self.pref[i^bits] for i in range(4)]
            s = dict(idx=idx, meta=dict(preference=p,flip=flip), map_sha256="map",
                     signal_sha256=signal_hash(idx,p,flip!="off"))
            base = dict(extra_sha256="map")
            verify(s,row,flip,base)
            for field in ("signal_sha256","map_sha256"):
                with self.assertRaises(ValueError):
                    verify(dict(s,**{field:"bad"}),row,flip,base)
            altered = copy.deepcopy(s)
            altered["meta"]["preference"].reverse()
            with self.assertRaises(ValueError):
                verify(altered,row,flip,base)
        self.assertNotEqual(signal_hash(idx,p,True),signal_hash(idx,p,False))

    def test_order_and_blank(self):
        q = dict(question_id="loc",option_ids={"A":"no-visible-defect","B":"lower-right",
                  "C":"upper-right","D":"lower-left","E":"upper-left"})
        row = dict(questions=dict(loc=q,vis=dict(question_id="v",option_ids={"B":"No"}),
                                  type=dict(question_id="t")), visibility="normal")
        z = answer(row,dict(loc=dict(option_order=list(q["option_ids"].values()),
                        pred="A", logits=[4,3,2,1,3]),v=dict(pred="B"),t={}))
        self.assertEqual((z["forced"],z["actual"],z["logits"]),(3,-1,[3,2,1,3]))
