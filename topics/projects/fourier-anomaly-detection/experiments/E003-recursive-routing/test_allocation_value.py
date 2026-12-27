"""D141. Small complete counterexamples for storage and the optimistic image bound."""
import itertools
from unittest import TestCase

import numpy as np
import allocation_value as v


class AllocationValue(TestCase):
    def test_weighted_raw_disorder(self):
        a=np.array([2,1,1,5])
        b=np.array([3,1,2,3])
        w=np.array([[1]*4,[2,0,3,1],[0,2,0,0]])
        q=v.priorities(a,b,w)
        for result,row in zip(q,w,strict=True):
            z=list(zip(np.repeat(a,row),np.repeat(b,row)))
            oracle=[abs(np.sign(x-u)-np.sign(y-r))/2 for (x,y),(u,r) in itertools.combinations(z,2)]
            self.assertEqual(result,sum(oracle)/len(oracle))
        self.assertEqual(q[2],0)
        self.assertEqual(v.priorities(np.arange(4),-np.arange(4),w[:1])[0],1)
        with self.assertRaises(AssertionError):
            v.priorities(a,b,np.array([[1,0,0,0]]))

    def test_equal_ranks(self):
        p=v.choices(np.array([[.4,.4,.6],[.3,.9,.5],[0,0,0]]))
        self.assertEqual(np.argmin(p["unstable"],axis=1).tolist(),[2,1,0])
        self.assertEqual(np.argmin(p["reverse"],axis=1).tolist(),[0,0,0])
        for i in range(16):
            self.assertEqual(v.key(v.decode(i,4)),i)

    def test_overlap_is_not_additive(self):
        Y=np.array([True,True,True,False,False])
        T=np.array([True,True,False,False,False])
        r=Y.copy()
        x=~Y
        z=v.image_minimum(Y,T,r,x,[2,3,1])
        self.assertEqual((z["need_tiny"],z["need_all"],z["need_fp"],z["r_images"]),(2,3,1,4))
        with self.assertRaises(AssertionError):
            v.image_minimum(Y,T,r,x,[3,3,1])

    def test_literal_minimum(self):
        rng=np.random.default_rng(141)
        for _ in range(64):
            y,t,r,x=rng.integers(0,2,(4,8)).astype(bool)
            t=t&y
            def count(a):
                return [int((a&u).sum()) for u in (t,y,~y)]
            req=count(r)
            req[0]-=1
            req[2]+=1
            good=[]
            for j in range(256):
                h,a,f=count(np.where(v.decode(j,8),r,x))
                if h>=req[0] and a>=req[1] and f<=req[2]:
                    good.append(j.bit_count())
            self.assertEqual(v.image_minimum(y,t,r,x,req)["r_images"],min(good))

    def test_storage_and_compensation(self):
        def row(name,small,rich):
            return dict(dataset="d",product=name,normal=8,tiny=5,positive=20,timed=1,
                x_tiny_tp=small,x_tp=small,x_fp=0,r_tiny_tp=3,r_tp=3,r_fp=0,p_tiny_tp=3,p_tp=3,p_fp=0,
                x_bytes=2,r_bytes=rich,x_transfer=1,r_transfer=rich-1)
        # Both A and B hurt, C offsets one of them. A has the larger library.
        rows=[row("A",2,10),row("B",2,6),row("C",4,6)]
        plans,cards,needed,rec,scope=v.subset(rows)
        self.assertEqual([p["mask"] for p in plans],[5,5,4])
        self.assertEqual(plans[0]["resident"],10)
        self.assertTrue(plans[2]["guard"])
        self.assertFalse(rec(7,"x")["guard"])
        self.assertEqual(scope["passed"],2)
        self.assertEqual(sum(c["total"] for c in cards),24)
        self.assertEqual(sum(c["necessary"] for c in needed if c["rule"]=="local"),2)
        with self.assertRaises(AssertionError):
            v.subset(rows[::-1])

    def test_integer_boundary(self):
        self.assertTrue(v.passes((48,98,11),(49,98,10),(50,100,10),(100,100,100)))
        self.assertFalse(v.passes((48,98,11),(49,98,10),(50,100,10),(99,100,100)))
        self.assertFalse(v.passes((48,98,11),(49,98,10),(50,100,10),(100,100,99)))

    def test_estimate_uses_complete_pairs(self):
        import allocation_study as a
        u={str(i):dict(dataset=a.am.DS[i//100],product="p") for i in range(200)}
        values={(sid,k,j):(12-j if k==a.R else 3+j) for sid in u for k in (a.R,a.X) for j in (0,1)}
        plans=[dict(rule="check",dataset=d,rich=r) for d,r in zip(a.am.DS,['["p"]','[]'])]
        x=a.replay(plans,u,{"synthetic":values})
        self.assertEqual([j["requests"] for j in x],[200,200,400])
        self.assertEqual([j["p50_ms"] for j in x],[11.5,3.5,7.5])
        self.assertEqual(x[-1]["p95_ms"],12)
        self.assertEqual(x[-1]["mean_saved_ms"],4)
