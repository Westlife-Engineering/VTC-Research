import unittest

import numpy as np

from lt import attribute_response as audit


class AttributeResponse(unittest.TestCase):
    def test_semantic_reindex(self):
        menu = audit.swap.MENUS["loc"]
        def row(qid,options):
            return dict(view_id="x",questions=dict(loc=dict(question_id=qid,semantic_answer=menu[0],
                          option_ids=dict(zip("ABCDE",options)))))
        left,right = row("a",menu),row("b",menu[2:]+menu[:2])
        pred = dict(a=dict(option_order=menu,pred="C",logits=[1,1,5,0,0]),
                    b=dict(option_order=menu[2:]+menu[:2],pred="D",logits=[0,0,0,3,1]))
        stats = audit.singles(*audit.decoded([left],{"x":right},pred,"loc"))
        self.assertFalse(stats["original"]["actual"][0])
        self.assertTrue(stats["original"]["specific"][0])
        self.assertFalse(stats["original"]["unique"][0])
        self.assertEqual(stats["original"]["credit"][0],.5)
        self.assertEqual(stats["mean"]["margin"][0],1)
        self.assertFalse(stats["orders"]["flip"][0])

    def test_product_preference_cancels(self):
        y = np.array([0,1])
        z = np.array([[[8,0],[7,0]],[[9,0],[10,0]]],float)
        x,w = audit.differences(y,z,np.array([[0,1]]))
        a = audit.pair_stats(x,w)
        np.testing.assert_array_equal(a["gap"],[[1,-1]])
        np.testing.assert_array_equal(a["both_over_foil"],[[False,False]])
        self.assertEqual(audit.pair_stats(x.mean(1),w.mean(1))["direction"][0],.5)
        x1,w1 = audit.differences(y,z+[30,-1],np.array([[0,1]]))
        np.testing.assert_array_equal(x+w,x1+w1)

    def test_unequal_ties_on_shared_edges(self):
        rows = [dict(category=str(i//2)) for i in range(8)]
        edges = np.arange(8).reshape(4,2)
        v = {k:audit.pair_stats(np.array(g),np.zeros(4)) for k,g in
             (("a",[0,-1,1,-1]), ("b",[1,0,-1,1]))}
        records = list(audit.summaries(rows,edges,v,"a",50,2026))
        def get(base,k):
            return next(r for r in records if r["adapter"]=="b" and r["base"]==base and r["metric"]==k)
        self.assertEqual(get("","no_tie_win")["n"],3)
        self.assertEqual(get("a","no_tie_win")["n"],2)
        self.assertEqual(get("a","no_tie_win")["mean"],0)
        self.assertEqual(get("a","reverse_to_win")["up"],1)
        self.assertEqual(get("a","win_to_reverse")["up"],1)

    def test_prompt_and_letter_alignment(self):
        def row(i,opts,support="s",camera="C1"):
            return dict(view_id=str(i),category="product",camera=camera,source_panel="dev1",
                        support_view_ids=[support],visibility="visible",mask_pixels=4,
                        questions={"type":dict(semantic_answer=str(i%2),option_ids=dict(zip("ABCD",opts)),
                                               prompt="label "+opts),"loc":dict(semantic_answer="upper-left")})
        rows = [row(0,"0123"),row(1,"2301"),row(2,"0123","other"),row(3,"0123",camera="C2")]
        rev = {r["view_id"]:row(i,"2301" if i==0 else "0132") for i,r in enumerate(rows)}
        edges,tags,masks = audit.matches(rows,rev,"type")
        np.testing.assert_array_equal(edges,[[0,1]])
        self.assertEqual(masks["same_prompt"].sum(),1)
        self.assertEqual(masks["same_letters"].sum(),2)
        self.assertEqual(masks["same_prompt"][0,1,0],True)
        self.assertEqual(len(tags["same_loc_area2"]),1)

    def test_one_product_no_interval(self):
        table = list(audit.estimates([dict(category="x")]*3,np.array([[0,1],[0,2]]),
                                      dict(gap=np.array([2.,-1.])),50,7))
        self.assertEqual((table[0]["images"],table[0]["products"],table[0]["lo"]),(3,1,None))


if __name__ == "__main__":
    unittest.main()
