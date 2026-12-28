import unittest
import numpy as np

from lt import low_rank_audit as a


class LowRankAudit(unittest.TestCase):
    def test_nested_controls(self):
        def row(yes,panel="dev1",camera="C1"):
            return dict(category="a",camera=camera,yes=yes,panel=panel,support_view_ids=["s"])
        rows=[row("A"),row("B","dev2"),row("A"),row("B"),row("B",camera="C2")]
        groups={tag:list(zip(i,j)) for tag,i,j in a.subsets(rows,np.arange(2),np.arange(2,5),True)}
        self.assertEqual(groups["fixed"],[(0,2),(1,3)])
        self.assertEqual(groups["yes_A"],[(0,2)])
        self.assertEqual(groups["different"],[(0,3),(1,2)])
        self.assertEqual(groups["cross"],[(1,2),(1,3)])
        rows[2]["support_view_ids"]=["other"]
        with self.assertRaisesRegex(ValueError,"reference"):
            list(a.subsets(rows,np.arange(2),np.arange(2,5),True))

    def test_interaction(self):
        d=np.array([[1.,0.,-2.,2.],[0.,-1.,1.,2.]])
        np.testing.assert_array_equal(a.effects(d)[:,-1],[5.,2.])
        np.testing.assert_array_equal(a.effects(a.rank(d))[:,-1],[1.5,.5])
        shifted=d+np.array([4.,0.,3.,0.])
        self.assertFalse(np.array_equal(a.rank(d),a.rank(shifted)))
        np.testing.assert_array_equal(a.effects(shifted)[:,-1]-a.effects(d)[:,-1],1.)

    def test_uniform_shift_without_rank_change(self):
        z=np.array([[4.,4.,3.,3.],[2.,2.,1.,1.]])
        k=z+np.array([7.,0.,-9.,0.])
        self.assertEqual(a.effects(k.mean(0))[-1],16.)
        self.assertEqual(a.effects(a.rank(k[0]-k[1]))[-1],0.)

    def test_product_repeats_and_remix_draws(self):
        # Each product has a constant but different score offset. Match and remix can disagree.
        products=np.array(["x","x","y"])
        m=np.array([[5.],[6.],[2.]])
        n=np.array([[4.],[3.],[1.]])
        point,s=a.means(a.rank(m-n),products,100,11)
        center,b=a.auc_replicates(np.r_[m,n],[1]*3+[0]*3,np.tile(products,2),100,11)
        self.assertEqual(point[0],1.)
        self.assertAlmostEqual(center[0],7/9)
        self.assertTrue(np.all(s-b>=0))
        self.assertIsNone(a.means(m,["x"]*3,12,1)[1])

    def test_empty_fixed_menu(self):
        rows=[dict(category="x",camera="C",panel="dev1",support_view_ids=["s"],yes=y) for y in "AB"]
        sizes={tag:len(i) for tag,i,j in a.subsets(rows,np.array([0]),np.array([1]),False)}
        self.assertEqual((sizes["cell"],sizes["fixed"]),(1,0))


if __name__=="__main__":
    unittest.main()
