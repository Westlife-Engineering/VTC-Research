"""Synthetic 64-to-16 native answer transitions and pairing failures."""
import unittest

import numpy as np

from lt import recipe_attr as ra


class RecipeAttr(unittest.TestCase):
    def test_native(self):
        q = dict(answer="A", option_ids={"A":"Pit","B":ra.NONE,"C":"Scratch"})
        self.assertEqual([ra.answer(q,a) for a in ("A","B","C","A ")],
                         [ra.HIT,ra.EMPTY,ra.OTHER,ra.INVALID])

    def test_all_error_sets_and_product_draws(self):
        # Each exact error set appears twice as loss and once as recovery.
        errors = np.array([[2 if j & (1<<i) else 0 for i in range(3)] for j in range(1,8)])
        good = np.zeros_like(errors)
        b = np.vstack([good,good,errors,[[0,1,0],[0,0,0]]])
        a = np.vstack([errors,errors,good,[[0,0,3],[0,0,0]]])
        groups = np.resize([1,2,2,3],len(b))
        effects, masks = ra.paired(b,a,groups,80)
        self.assertEqual(len(masks),7)
        self.assertTrue(all((r["down"],r["up"],r["net_loss"]) == (2,1,1) for r in masks))
        self.assertEqual([r["down"] for r in effects],[8,8,9,14])
        self.assertEqual([r["up"] for r in effects],[4,5,4,7])
        self.assertEqual([r["net_loss"] for r in effects],[4,3,5,7])
        self.assertEqual(effects[2]["lost_invalid"],0)
        np.testing.assert_allclose([r["allocated"] for r in effects[:3]],7/3)
        weights = ra.rd.fc.product_matrix(groups,draws=80)
        delta = np.r_[np.ones(14),-np.ones(7),0,0]
        np.testing.assert_allclose([effects[-1]["loss_lo"],effects[-1]["loss_hi"]],
                                   ra.ci(weights @ delta),atol=1e-12)

    def test_multi_error_and_empty(self):
        b = np.array([[0,0,0],[0,1,0],[0,0,0]])
        a = np.array([[2,3,1],[0,0,0],[0,0,0]])
        rows, errors = ra.paired(b,a,np.arange(3),80)
        self.assertEqual(rows[0]["lost_other"],1)
        self.assertEqual(rows[1]["lost_invalid"],1)
        self.assertEqual(rows[1]["gained_empty"],1)
        self.assertEqual(rows[2]["lost_empty"],1)
        self.assertAlmostEqual(rows[1]["allocated"],-2/3)
        self.assertEqual(rows[-1]["net_loss"],0)
        self.assertEqual(errors[-1]["down"],1)
        self.assertEqual(errors[1]["up"],1)

    def test_pairing(self):
        row = dict(role="design",group_id=1,object_id=2,view_id=3,image_sha256="h",visibility="visible")
        with self.assertRaisesRegex(ValueError,"unpaired"):
            ra.visible_rows(dict(dev1=[row],dev2=[dict(row,view_id=5)]))
        data = np.zeros((4,3),int)
        self.assertRaises(ValueError,ra.paired,data,data[:-1],np.arange(4))
        self.assertRaises(ValueError,ra.paired,data,data+4,np.arange(4))

    def test_location_rank_is_not_a_native_hit(self):
        ids = ["ul",ra.NONE,"ur","ll","lr"]
        q = dict(letters="ABCDE",option_ids=dict(zip("ABCDE",ids)),answer="C",semantic_answer="ur")
        for vals,expected in [([2,5,4,1,1],ra.STRICT),([4,5,4,1,1],ra.TIED),
                              ([4,5,2,1,1],ra.BEHIND),([4,5,2,4,1],ra.BEHIND_TIED)]:
            p = dict(pred="B",option_order=ids,logits=vals)
            self.assertEqual(ra.loc_rank(q,p),expected)
            self.assertEqual(ra.answer(q,p["pred"]),ra.EMPTY)
        p["option_order"] = ids[::-1]
        self.assertRaises(ValueError,ra.loc_rank,q,p)

    def test_location_conditioning(self):
        b = np.array([[0,0,0],[0,1,0],[0,0,1],[0,0,0],[0,0,0],[0,0,0]])
        a = np.array([[0,0,1],[0,0,1],[0,0,0],[2,1,1],[0,0,2],[0,1,0]])
        ranks = np.array([ra.STRICT,ra.TIED,ra.TIED,ra.BEHIND_TIED,ra.BEHIND,ra.STRICT])
        rows = list(ra.location(b,a,ranks,ranks))
        self.assertEqual([(r["changed"],r["loc_wrong"],r["empty"]) for r in rows],
                         [(4,3,2),(4,4,3),(1,1,1),(1,1,1)])
        self.assertEqual((rows[0]["strict_both_hit"],rows[0]["tied"],rows[0]["behind_tied_max"]),
                         (1,0,1))
        self.assertEqual(rows[2]["tied"],1)


if __name__ == "__main__":
    unittest.main()
