"""A2 independent checks on synthetic grouped questionnaires."""
from random import Random
import unittest

from lt import exposure_review as ar


def item(i, state="visible", product="p", code="HS", loc="ul", area=100):
    return dict(group_id=str(i),visibility=state,category=product,camera="c",
                mask_pixels=area if state=="visible" else 0,code=code,loc=loc)


class Checks(unittest.TestCase):
    def test_group_shuffle(self):
        rows = [item(i) for i in range(16)]
        rng = Random(42)
        new = [r for i in range(0,16,4) for r in rng.sample(rows[i:i+4],4)]
        mapping = ar.order(rows,new)
        self.assertTrue(all(j//4 == i//4 for i,j in enumerate(mapping)))
        new[0],new[5] = new[5],new[0]
        with self.assertRaises(AssertionError):
            ar.order(rows,new)

    def test_prior_tie_and_fallback(self):
        train = [item(1),item(2,code="AK"),item(3,product="q")]
        test = [item(4),item(5,product="z"),item(6,product="q")]
        guess,seen,tied=ar.lookup(train,test,"type")
        self.assertEqual(guess.tolist(),["AK","HS","HS"])
        self.assertEqual(seen.tolist(),[True,False,True])
        self.assertEqual(tied.tolist(),[True,True,False])

    def test_ranking_alarm_and_tiny(self):
        self.assertTrue(ar.tiny(item(0,area=2621)))
        self.assertFalse(ar.tiny(item(0,area=2622)))
        rows=[item(0),item(1,"normal",code=ar.NONE,loc=ar.NONE),
              item(2,"invisible",code=ar.NONE,loc=ar.NONE)]
        raw=[{k:ar.truth(r,k) for k in ar.FIELDS} for r in rows]
        predictions=[(x,x.copy(),margin) for x,margin in zip(raw,[2,2,1])]
        raw[0]["type"]=ar.NONE
        scores=ar.curve(rows,predictions)
        self.assertEqual(scores["visible_singles_accuracy"],0)
        self.assertEqual(scores["visible_type_loc_concrete"],1)
        self.assertEqual(scores["tiny_vis_accuracy_n"],1)
        self.assertEqual(scores["auc_vs_both"],.75)
        self.assertEqual(scores["invisible_vis_alarm"],0)


if __name__=="__main__":
    unittest.main()
