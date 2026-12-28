import unittest
import numpy as np

from lt import action_ceiling as a


class TestCeiling(unittest.TestCase):
    def test_impossible_joint(self):
        # First workpiece has no single action getting both right. Second does.
        values=np.array([[[1,0],[0,1],[1,0]],[[1,1],[1,0],[0,1]]])
        shared,individual=a.upper(values)
        self.assertEqual(shared.tolist(),[0,1])
        self.assertEqual(individual.tolist(),[1,1])

    def test_ties(self):
        q=dict(letters=list("ABC"),option_ids=dict(A="HS",B=a.NONE,C="AK"),target=0)
        self.assertEqual(a.concrete(q,[4,9,4]),(1,0,.5))
        self.assertEqual(a.concrete(dict(q,target=2),[4,9,4]),(0,0,.5))
        self.assertEqual(a.concrete(q,[5,9,4]),(1,1,1))
        self.assertEqual(a.concrete(q,[3,2,4]),(0,0,0))

    def test_wide_rescues_and_losses(self):
        def sample(truths):
            return dict(image=a.ac.NEAR,actions={route:{m:[1,v,v] for m in ("first","forced","strict","share")}
                         for route,v in zip(a.ROUTES,truths,strict=True)})
        x=[sample([1,0,0,0,0,0,1]),sample([0,0,0,1,0,0,0]),sample([1,1,0,1,0,1,0])]
        v=next(r for r in a.ceilings(x,{}) if r["field"]=="type_loc" and r["unit"]=="image")
        self.assertEqual([v[k] for k in ("overlap","rescue","lost","neither")],[1,1,1,0])
        self.assertEqual([v[k] for k in ("unique_edge","real_only","repeat_only")],[1,1,1])

    def test_hit_geometry(self):
        mass=np.zeros((16,16),dtype=int)
        mass[1,1]=5
        mass[2,2]=10
        mass[15,15]=20
        cells=dict(primary=7,near=9,second=63,edge=63)
        counts=a.foreground(mass,cells)
        self.assertEqual(counts,dict(primary=0,near=10,second=20,edge=20))
        self.assertEqual(set(a.strata(dict(mass=counts))),{"all","miss","miss_near_hit","miss_second_hit"})
        with self.assertRaises(ValueError):
            a.foreground(mass*0,cells)

    def test_cluster_auc(self):
        s=np.array([[.5,.5],[.5,1.],[.5,.5],[.5,1.]])
        x,y=a.auc_replicates(s,[False,True,False,True],["a","a","b","b"],40,1)
        self.assertTrue(np.allclose(x,[.5,1.]))
        self.assertTrue(np.all(y==x))


if __name__=="__main__":
    unittest.main()
