"""Synthetic paired values only. No model, group records or prompts read."""
import unittest
import numpy as np
import sign_control as s


def rows(n,role="A",sizes=None):
    gids=np.repeat(np.arange(len(sizes)),sizes) if sizes is not None else np.arange(n)
    return [dict(dataset="Q",product="first",id=f"image{j:03d}",group_id=f"group{gids[j]}",
                 role=role,label=int(j%3>0 and role=="A"),tiny=bool(j%3==1 and role=="A")) for j in range(n)]


class Sign(unittest.TestCase):
    def test_groups_and_signs(self):
        x=rows(10,sizes=[2,2,2,2,1,1])
        b=np.array([0,1,1,0,0,1,0,0,1,1],bool)
        u=np.arange(10,dtype=float)
        v=u+[1,-1,2,-1,2,2,-1,-1,0,4]
        (forward,reverse),c=s.randomize(x,b,u,v,np.random.default_rng(42),n=200)
        np.testing.assert_array_equal(forward[0],np.where(b,v,u))
        np.testing.assert_array_equal(reverse[0],np.where(b,u,v))
        np.testing.assert_array_equal(np.minimum(forward,reverse),np.tile(np.minimum(u,v),(201,1)))
        np.testing.assert_array_equal(np.maximum(forward,reverse),np.tile(np.maximum(u,v),(201,1)))
        self.assertEqual(c["flexible"],3)
        self.assertEqual(c["mutable_rows"],6)
        self.assertEqual(c["same_group_only"],3)
        self.assertEqual(c["tied"],1)
        recovered=np.where(b,forward>reverse,reverse>forward)
        for signs in recovered:
            self.assertEqual(sorted(tuple(signs[block]) for block in ([0,1],[3,2],[4,5])),
                             [(False,True),(True,False),(True,True)])
            np.testing.assert_array_equal(signs[6:],(v>u)[6:])
        self.assertGreater(c["changed_max"],0)

    def test_constant_sign_and_no_label_use(self):
        x=rows(40)
        b=np.arange(40)%2==0
        u=np.arange(40,dtype=float);v=u+1
        for r in x:
            del r["label"],r["tiny"]
        (a,c),info=s.randomize(x,b,u,v,np.random.default_rng(4),n=100)
        self.assertEqual(info["changed_max"],0)
        self.assertEqual(info["flexible"],0)
        x[0]["role"]="calibration"
        with self.assertRaises(AssertionError):
            s.randomize(x,b,u,v,np.random.default_rng(4))

    def test_strict_ties_and_both_sides(self):
        ev=np.array([[0,1,1,2,1,0],[1,1,1,0,0,0],[0,1,2,2,0,2]],float)
        cal=np.stack([np.full(20,i) for i in (1.,0.,2.)])
        cal[:,-1]=3
        x=rows(6)
        den,truth,events=s.result(x,ev,cal)
        np.testing.assert_array_equal(den,[2,4,2])
        np.testing.assert_array_equal(truth,[0,0,1])
        for r in range(1,3):
            for branch,(i,j) in enumerate(((r,r),(r,0),(0,r))):
                a=np.array([e>sorted(cal[j])[18] for e in ev[i]])
                b=ev[0]>1
                for k,subset in enumerate(([1,4],[1,2,4,5],[0,3])):
                    self.assertEqual(events[r-1,branch,k,0],sum(a[m] and not b[m] for m in subset))
                    self.assertEqual(events[r-1,branch,k,1],sum(not a[m] and b[m] for m in subset))

    def test_zero_denominator(self):
        a=np.array([[1,1],[2,2],[0,1]],float)
        x=rows(2)
        x[1]["tiny"]=False
        v=s.result(x,a,a)
        events,m=s.conditions("Q","first",[v,v],["left","right"])
        self.assertEqual(len(events),12)
        self.assertTrue(all(r["observed_forward_minus_reverse"]==0 for r in m))


if __name__=="__main__":
    unittest.main()
