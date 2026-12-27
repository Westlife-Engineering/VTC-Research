import unittest
import numpy as np
from control import digest
import swap_plan as plan
import swap_router as route


class Swaps(unittest.TestCase):
    def test_blind(self):
        fields={}
        for role in ("A","calibration"):
            for branch in ("H","L"):
                for j in range(7):
                    fields[digest([role,branch,j])]=("prod",role,branch,str(j//2))
        a,summary=plan.blind(fields)
        again,_=plan.blind(dict(reversed(list(fields.items()))))
        self.assertEqual(a,again)
        self.assertEqual(len(summary),4)
        for i,k in a.items():
            self.assertNotEqual(fields[i][3],fields[k][3])
            self.assertEqual(fields[i][:3],fields[k][:3])
            self.assertTrue(a[k]==i or a[a[k]]==i)

    def test_inseparable(self):
        self.assertEqual(plan.exchange({"a":1}),{"a":"a"})
        self.assertEqual(plan.exchange({"a":1,"b":1}),{"a":"a","b":"b"})
        result=plan.exchange({"a":1,"b":1,"c":2})
        self.assertEqual(sum(k==v for k,v in result.items()),1)
        self.assertEqual(set(result.values()),set(result))

    def test_geometry(self):
        i,j=digest("i"),digest("j")
        a=np.random.default_rng(1).random(576,dtype="f4")
        seq=np.argsort(a)
        origin=seq[::3]
        table={i:dict(order=origin.tolist(),donor=j,branch="H"),
               j:dict(order=list(range(192)),donor=i,branch="H")}
        for arm in route.ALL:
            out,info=route.select(arm,i,table,a)
            self.assertEqual(len(set(out)),192)
            self.assertEqual(len(set(out)&set(origin)),info["shared"])
            self.assertEqual(info["branch"],"H")
            self.assertEqual(info["source_visual"],j if arm==plan.SWAP else i)
            again=route.select(arm,i,table,a)[0]
            np.testing.assert_array_equal(out,again)
            if arm==plan.CONTROL:np.testing.assert_array_equal(out,origin)
            if arm==plan.ROTATE:np.testing.assert_array_equal(out,575-origin)
            if arm==plan.SWAP:np.testing.assert_array_equal(out,np.arange(192))
            if arm==plan.BIN:
                rank=np.argsort(seq)
                np.testing.assert_array_equal(rank[out]//24,rank[origin]//24)
            if arm!=plan.CONTROL:self.assertLess(info["shared"],192)
        table[j]["branch"]="L"
        with self.assertRaises(AssertionError):route.select(plan.SWAP,i,table)

    def test_tied_rank(self):
        a=np.zeros(576,dtype="f4")
        np.testing.assert_array_equal(route.bands(a).flatten(),np.arange(576))
        first=np.arange(192)
        x=route.permuted(plan.BIN,digest("1"),first,a)
        self.assertEqual(set(x),set(first))
        self.assertFalse(np.array_equal(x,first))
        a[0]=np.nan
        with self.assertRaises(AssertionError):route.bands(a)


if __name__=="__main__":
    unittest.main()
