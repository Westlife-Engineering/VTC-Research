import unittest
import numpy as np
from unittest.mock import patch

import joint_review as jr


class Test(unittest.TestCase):
    def test_degenerate_and_complementary(self):
        rng=np.random.default_rng(43)
        for use in ("and","or"):
            for tie in (False,True):
                c=rng.integers(3,9,size=41).astype(float)
                z=c if tie else -c
                t=np.array([0.,3.,4.,5.,6.,7.,8.,9.])
                v=t if tie else -t
                key={f"{i:02d}":[i] for i in range(len(c))}
                w=np.vstack([np.ones_like(c,int),1-np.eye(len(c),dtype=int)])
                x=jr.rx.ranks(c,t,w)
                y=jr.rx.ranks(z,v,w)
                q=jr.rx.fit(x,y,w,use=="and")
                with patch.object(jr.p,"BASE",1):
                    o,audit=jr.boundary(x,y,q,jr.am.cut(c),jr.am.cut(z),t,v,c,z,use,key,w)
                count=0
                for i in range(len(c)):
                    ix=np.arange(len(c))!=i
                    aa,bb=c[ix],z[ix]
                    op=min if use=="and" else max
                    tag=sorted(op(sum(aa<a),sum(bb<b)) for a,b in zip(aa,bb))[37]
                    count+=int(op(sum(aa<c[i]),sum(bb<z[i]))>tag)
                self.assertEqual(count,audit["loo_fp"])
                if tie:
                    np.testing.assert_array_equal(o.alarm[0],t>jr.am.cut(c))

    def test_counterfactual(self):
        q=np.array([2])
        a=np.array([[0,1,2,3,4,5]])
        b=np.array([[0,2,1,4,0,3]])
        records=[dict(label=y,tiny=False,group_id=i) for i,y in enumerate((0,0,1,1,0,1))]
        m=np.ones(6,bool)
        obs=jr.rx.expose(a,b,q,True)
        r=list(jr.allocation(obs,a[0]>2,a[0]>2,records,m))
        row=next(z for z in r if z["size"]=="all")
        self.assertEqual(row["calls"],3)
        self.assertEqual(row["early_error"],1)
        self.assertEqual(row["late_error"],0)
        self.assertAlmostEqual(row["matched"],4/3)
        self.assertAlmostEqual(row["change"],4/3)
        self.assertEqual(sum(v["correct"] for v in r[:3]),row["correct"])

    def test_alarm_shape(self):
        v=np.zeros((jr.p.BASE,4))
        v[0]=[1,12,2,11.9]
        self.assertEqual(jr.counts(v),(1,12,2))
        with self.assertRaises(AssertionError):
            jr.counts(v[:, :3])

    def test_directions(self):
        a=np.array([[2,4]])
        b=np.array([[4,2]])
        left=jr.rx.expose(a,b,np.array([5]),True)
        right=jr.rx.expose(b,a,np.array([5]),True)
        np.testing.assert_array_equal(left.alarm,right.alarm)
        self.assertFalse(np.array_equal(left.exposed,right.exposed))


if __name__=="__main__":
    unittest.main()
